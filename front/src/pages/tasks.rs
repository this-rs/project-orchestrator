use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::tasks::{TaskListed, TaskSeen, TaskStatus, UpdateTaskRequest};
use uuid::Uuid;

use super::notes::{Tags, tags_in, with_all};
use super::proposals::OfProject;
use crate::address::keep;
use crate::api;
use crate::nav::Concept;
use crate::reading::{Known, Paged};
use crate::shell::{Here, listed};
use crate::ui::{
    Action, Choice, Empty, Explained, Fact, Field, FilterBar, Form, ListOrBoard, Listing, Notices,
    OnBoard, Page, Priority, RelativeTime, RemoveAll, Row, RowMenu, Select, Selection, Status,
    StatusChoice, TextArea, Tick, board, icon, on_the_board, use_notices, words,
};
use crate::{tr, trn};

/// How many are read at once: in the list, and in a column of the board.
const AT_ONCE: usize = 50;
const IN_A_COLUMN: usize = 20;
/// The filter that keeps everything.
const ALL: &str = "";

impl Known for TaskListed {
    fn id(&self) -> Uuid {
        self.task.id
    }
}

pub fn at(id: Uuid) -> String {
    format!("/api/tasks/{id}")
}

pub fn title_of(task: &TaskSeen) -> String {
    let title = task.title.clone().filter(|it| !it.trim().is_empty());
    title
        .or_else(|| words::title(&task.description))
        .unwrap_or_else(|| tr!("tasks.list.untitled"))
}

/// What it says after its title.
fn says(task: &TaskSeen) -> String {
    match &task.title {
        Some(title) if !title.trim().is_empty() => words::gist(&task.description),
        _ => words::preview(&task.description),
    }
}

/// Changes a task, and says so.
pub fn change(
    notices: Notices,
    id: Uuid,
    change: UpdateTaskRequest,
    done: String,
    failed: impl FnOnce() + 'static,
) {
    leptos::task::spawn_local(async move {
        match api::change(Method::PATCH, &at(id), Some(&change)).await {
            Ok(()) => notices.done(done),
            Err(why) => {
                notices.failed(why.said());
                failed();
            }
        }
    });
}

pub fn to_status(status: TaskStatus) -> UpdateTaskRequest {
    UpdateTaskRequest {
        status: Some(status),
        ..Default::default()
    }
}

/// The tasks, those of highest priority first, page by page. `kept`: the filters.
pub fn tasks(
    at_once: usize,
    kept: impl Fn() -> Vec<(&'static str, String)> + 'static,
) -> Paged<TaskListed> {
    listed("/api/tasks", at_once, EntityType::Task, kept)
}

#[component]
pub fn Tasks() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (status, project, view) = (kept("status"), kept("project"), kept("view"));
    keep([("status", status), ("project", project), ("view", view)]);
    let on_the_board = on_the_board(view);

    let statuses = TaskStatus::ALL.map(|it| Choice::new(it.to_string(), it.word()));
    let statuses = with_all(tr!("tasks.list.allStatuses"), statuses);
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
    let count = RwSignal::new(None);
    let statuses = StoredValue::new(statuses);
    view! {
        <Page title=Concept::Tasks.name() says=tr!("nomenclature.tasks.description") count=count
            under=ViewFnOnce::from(move || view! {
                <Explained key="tasks" what=tr!("nomenclature.tasks.what") why=tr!("nomenclature.tasks.why")
                    different=tr!("nomenclature.tasks.different") />
                <FilterBar on=on on_clear=clear beside=ViewFnOnce::from(move || view! { <ListOrBoard view=view /> })>
                    <OfProject value=project />
                    <Show when=move || !on_the_board.get()>
                        <Select label=tr!("tasks.list.allStatuses") choices=statuses.get_value() value=status />
                    </Show>
                </FilterBar>
            })>
            <Show when=move || on_the_board.get() fallback=move || view! { <List status=status project=project on=on count=count clear=clear /> }>
                <TaskBoard kept=move || vec![("project_id", project.get())] count=count />
            </Show>
        </Page>
    }
}

#[component]
fn List(
    status: RwSignal<String>,
    project: RwSignal<String>,
    on: Signal<Vec<String>>,
    count: RwSignal<Option<usize>>,
    clear: Callback<()>,
) -> impl IntoView {
    let here = Here::using();
    let tasks = tasks(AT_ONCE, move || {
        vec![("status", status.get()), ("project_id", project.get())]
    });
    Effect::new(move |_| count.set(tasks.total()));
    let ticked = Selection::default();
    // What one looks at changed: what was ticked before is not in sight.
    Effect::new(move |_| {
        status.track();
        project.track();
        ticked.clear();
    });
    let (removes, edits) = (
        RwSignal::new(Vec::<Uuid>::new()),
        RwSignal::new(None::<TaskSeen>),
    );
    let again = Callback::new(move |()| tasks.again());
    let row = move |it: TaskListed| {
        let TaskListed {
            task,
            plan_id,
            plan_title,
        } = it;
        let id = task.id;
        let of = tr!("tasks.list.select", title = title_of(&task));
        let in_sight = Callback::new(move |()| tasks.ids());
        let stands = Callback::new(move |status| tasks.amend(id, |it| it.task.status = status));
        view! {
            <TaskRow task=task edits=edits stands=stands again=again
                leading=ViewFnOnce::from(move || view! { <Tick id=id of=of selection=ticked shown=in_sight /> })
                facts=ViewFnOnce::from(move || view! { <InPlan id=plan_id title=plan_title /> }) />
        }
    };
    let how_many = |shown: usize, total: usize| {
        if shown < total {
            tr!("tasks.list.loaded", loaded = shown, total = total)
        } else {
            trn!("tasks.list.count.one", "tasks.list.count.other", total)
        }
    };
    let nothing = move || {
        if !on.read().is_empty() {
            return view! {
                <Empty title=tr!("tasks.list.emptyFilteredTitle") says=tr!("tasks.list.emptyFilteredBody")
                    action=ViewFnOnce::from(move || view! {
                        <button type="button" class="vw-bouton" on:click=move |_| clear.run(())>{tr!("tasks.actions.clear")}</button>
                    }) />
            }
            .into_any();
        }
        // One is written in a plan.
        let plans = Concept::Plans.at(&here.slug.read());
        view! {
            <Empty title=tr!("tasks.list.emptyPristineTitle") says=tr!("tasks.list.emptyPristineBody")
                action=ViewFnOnce::from(move || view! {
                    <a class="vw-bouton vw-bouton--primaire" href=plans>{tr!("tasks.list.openPlans")}</a>
                }) />
        }
        .into_any()
    };
    view! {
        <Listing list=tasks ticked=ticked label=tr!("tasks.list.listLabel") how_many=how_many nothing=nothing row=row
            on_delete=Callback::new(move |ids| removes.set(ids)) />
        <Show when=move || !removes.read().is_empty()>
            <RemoveAll ids=removes at=at
                title=|n| trn!("tasks.list.bulkTitle.one", "tasks.list.bulkTitle.other", n)
                says=|n| trn!("front.tasks.bulkBody.one", "front.tasks.bulkBody.other", n)
                gone=|n| trn!("tasks.list.deletedMany.one", "tasks.list.deletedMany.other", n)
                on_done=Callback::new(move |()| { ticked.clear(); tasks.again(); }) />
        </Show>
        {move || edits.get().map(|task| view! { <Edit task=task edits=edits on_done=again /> })}
    }
}

/// The plan of a task, in a line of facts.
#[component]
pub fn InPlan(id: Uuid, title: String) -> impl IntoView {
    let here = Here::using();
    let says = tr!("tasks.list.planTitle", title = title);
    view! {
        <a class="po-fact po-fact--leads" href=here.one(Concept::Plans, id) title=says>
            {icon(Concept::Plans.icon())}<bdi>{title}</bdi>
        </a>
    }
}

/// A task, in a list: of the workspace, or of its plan.
#[component]
pub fn TaskRow(
    task: TaskSeen,
    edits: RwSignal<Option<TaskSeen>>,
    /// Another status was chosen: it is shown before the server says it.
    stands: Callback<TaskStatus>,
    /// The list is to be read again.
    again: Callback<()>,
    #[prop(optional, into)] leading: ViewFnOnce,
    /// What is known of it in this list, after its priority.
    #[prop(optional, into)]
    facts: ViewFnOnce,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = task.id;
    let choose = Callback::new(move |status: TaskStatus| {
        let done = tr!("tasks.toast.statusUpdated");
        let failed = move || {
            again.try_run(());
        };
        change(notices, id, to_status(status.clone()), done, failed);
        stands.run(status);
    });
    let edited = task.clone();
    let delete = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    again.try_run(());
                    notices.done(tr!("tasks.list.deleted"));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let actions = vec![
        Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
            edits.set(Some(edited.clone()))
        }),
        Action::new(tr!("tasks.actions.delete"), lu::LuTrash2, delete).once_sure(
            tr!("tasks.list.deleteTitle"),
            trn!("front.tasks.bulkBody.one", "front.tasks.bulkBody.other", 1),
        ),
    ];
    let title = title_of(&task);
    let menu_of = title.clone();
    let (says, tone) = (says(&task), task.status.tone());
    let over = task.status == TaskStatus::Completed;
    let when = task.updated_at.unwrap_or(task.created_at);
    view! {
        <Row title=title href=here.one(Concept::Tasks, id) says=says tone=Signal::stored(tone) over=Signal::stored(over)
            leading=leading
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when.timestamp_millis() /> })
            facts=ViewFnOnce::from(move || view! {
                <StatusChoice status=Signal::stored(task.status) on_choice=choose />
                <Priority of=task.priority />
                {facts.run()}
                <Assigned to=task.assigned_to />
                <Tags tags=task.tags />
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

/// Who does it: a person, or an agent.
#[component]
pub fn Assigned(to: Option<String>) -> impl IntoView {
    let to = to.filter(|it| !it.is_empty())?;
    let title = tr!("tasks.list.assignedTo", name = to);
    Some(view! { <Fact drawing=lu::LuUser title=title says=format!("@{to}") /> })
}

/// Changes what a task says.
#[component]
pub fn Edit(
    task: TaskSeen,
    /// The one that is changed: none closes the sheet.
    edits: RwSignal<Option<TaskSeen>>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let id = task.id;
    let number = |n: Option<String>| RwSignal::new(n.unwrap_or_default());
    let title = RwSignal::new(task.title.unwrap_or_default());
    let description = RwSignal::new(task.description);
    // What is said once can be changed, not taken back.
    let (priorities, complexities) = (
        from_one_to_ten(task.priority.is_none()),
        from_one_to_ten(task.estimated_complexity.is_none()),
    );
    let priority = number(task.priority.map(|n| n.to_string()));
    let complexity = number(task.estimated_complexity.map(|n| n.to_string()));
    let tags = RwSignal::new(task.tags.join(", "));
    let (open, wrong, busy) = (
        RwSignal::new(true),
        RwSignal::new(None),
        RwSignal::new(false),
    );
    Effect::new(move |_| {
        if !open.get() {
            edits.set(None);
        }
    });
    let save = move || {
        let called = title.read_untracked().trim().to_string();
        if called.is_empty() {
            return wrong.set(Some(tr!("forms.error.title")));
        }
        busy.set(true);
        let changed = UpdateTaskRequest {
            title: Some(called),
            description: Some(description.read_untracked().trim().to_string()),
            priority: priority.read_untracked().parse().ok(),
            estimated_complexity: complexity.read_untracked().parse().ok(),
            tags: Some(tags_in(&tags.read_untracked())),
            ..Default::default()
        };
        leptos::task::spawn_local(async move {
            match api::change(Method::PATCH, &at(id), Some(&changed)).await {
                Ok(()) => {
                    on_done.try_run(());
                    notices.done(tr!("tasks.list.updated"));
                    open.try_set(false);
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    view! {
        <Form title=tr!("tasks.list.editTitle") save=tr!("siteKnowledge.note.save") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.title") hint=tr!("forms.placeholder.taskTitle") value=title error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.taskDescriptionEdit") value=description rows=6 />
            <div class="po-form-pair">
                <Select label=tr!("forms.field.priority") choices=priorities value=priority titled=true />
                <Select label=tr!("forms.field.estComplexity") choices=complexities value=complexity titled=true />
            </div>
            <Field label=tr!("forms.field.tags") hint=tr!("forms.placeholder.tags") value=tags />
        </Form>
    }
}

/// With `–` for what nobody said.
pub fn from_one_to_ten(unsaid: bool) -> Vec<Choice> {
    let numbers = (1..=10).map(|n| Choice::new(n.to_string(), n.to_string()));
    if unsaid {
        with_all("–".to_string(), numbers)
    } else {
        numbers.collect()
    }
}

// ============================================================================
// The board
// ============================================================================

impl OnBoard for TaskListed {
    type Status = TaskStatus;
    type Change = UpdateTaskRequest;
    const CARRIED: &'static str = "application/x-po-task";

    fn at(&self) -> String {
        at(self.id())
    }

    fn to(status: TaskStatus) -> UpdateTaskRequest {
        to_status(status)
    }
}

/// The tasks by status: those that the filters keep.
#[component]
pub fn TaskBoard(
    kept: impl Fn() -> Vec<(&'static str, String)> + Clone + 'static,
    count: RwSignal<Option<usize>>,
    /// They are all of the same plan, that one knows.
    #[prop(optional)]
    of_one_plan: bool,
) -> impl IntoView {
    let read = move |status: TaskStatus| {
        let (kept, status) = (kept.clone(), status.to_string());
        tasks(IN_A_COLUMN, move || {
            let mut kept = kept();
            kept.push(("status", status.clone()));
            kept
        })
    };
    let card = move |it: TaskListed, moves| view! { <Card it=it moves=moves plan=!of_one_plan /> };
    board(read, count, tr!("kanban.empty.task"), card)
}

#[component]
fn Card(it: TaskListed, moves: Callback<TaskStatus>, plan: bool) -> impl IntoView {
    let here = Here::using();
    let TaskListed {
        task,
        plan_id,
        plan_title,
    } = it;
    view! {
        <a class="po-row-link" href=here.one(Concept::Tasks, task.id) draggable="false"><bdi>{title_of(&task)}</bdi></a>
        <div class="po-row-facts">
            <StatusChoice status=Signal::stored(task.status) on_choice=moves />
            <Priority of=task.priority />
            {plan.then(|| view! { <InPlan id=plan_id title=plan_title /> })}
            <Assigned to=task.assigned_to />
        </div>
    }
}
