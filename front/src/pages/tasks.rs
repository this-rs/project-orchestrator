use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::tasks::{TaskListed, TaskSeen, TaskStatus, UpdateTaskRequest};
use uuid::Uuid;

use super::notes::{Tags, page, tags_in, with_all};
use super::proposals::OfProject;
use crate::address::keep;
use crate::api::{self, with_query};
use crate::live;
use crate::nav::Concept;
use crate::reading::{Answer, Known, Paged, Shape, paged};
use crate::shell::Here;
use crate::ui::{
    Action, Choice, Each, Empty, Explained, Fact, Field, FilterBar, Form, More, Notices, Page,
    Priority, RelativeTime, RemoveAll, Row, RowMenu, Rows, RowsToCome, Select, Selection, Status,
    StatusChoice, TextArea, Tick, TickedBar, TryAgain, icon, use_notices, words,
};
use crate::{tr, trn};

/// How many are read at once: in the list, and in a column of the board.
const AT_ONCE: usize = 50;
const IN_A_COLUMN: usize = 20;
/// The filter that keeps everything.
const ALL: &str = "";
/// How the tasks are looked at, in the address: in a list, unless it says so.
const BOARD: &str = "board";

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

/// What a list of the tasks is looked at through.
#[derive(Clone, Copy)]
struct Looked {
    status: RwSignal<String>,
    project: RwSignal<String>,
}

impl Looked {
    /// The tasks, those of highest priority first, page by page. `of`: a status, instead of the one that is looked at.
    fn tasks(self, at_once: usize, of: Option<TaskStatus>) -> Paged<TaskListed> {
        let (here, live) = (Here::using(), live::using());
        let of = of.map(|it| it.to_string());
        paged(at_once, move || {
            live.follow(EntityType::Task);
            let status = of.clone().unwrap_or_else(|| self.status.get());
            let (slug, project) = (here.slug.get(), self.project.get());
            move |offset: usize, limit: usize| {
                let (offset, limit) = (offset.to_string(), limit.to_string());
                let kept = |value: &str| Some(value.to_string()).filter(|it| !it.is_empty());
                let (status, project) = (kept(&status), kept(&project));
                let query = [
                    ("workspace_slug", Some(&*slug)),
                    ("project_id", project.as_deref()),
                    ("status", status.as_deref()),
                    ("offset", Some(&*offset)),
                    ("limit", Some(&*limit)),
                ];
                let at = with_query("/api/tasks", &query);
                async move { page(&at).await }
            }
        })
    }
}

#[component]
pub fn Tasks() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let looked = Looked {
        status: kept("status"),
        project: kept("project"),
    };
    let (Looked { status, project }, view) = (looked, kept("view"));
    keep([("status", status), ("project", project), ("view", view)]);
    let on_the_board = Memo::new(move |_| *view.read() == BOARD);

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
    let views = move || {
        let way = |board: bool, drawing, says: String| {
            let is_it = move || on_the_board.get() == board;
            let choose = move |_| view.set(if board { BOARD } else { "" }.to_string());
            view! {
                <button type="button" class="po-icon-button" class:po-icon-button--on=is_it aria-pressed=move || is_it().to_string()
                    aria-label=says.clone() title=says on:click=choose>{icon(drawing)}</button>
            }
        };
        view! {
            {way(false, lu::LuList, tr!("ui.viewToggle.list"))}
            {way(true, lu::LuColumns3, tr!("ui.viewToggle.board"))}
        }
    };
    view! {
        <Page title=Concept::Tasks.name() says=tr!("nomenclature.tasks.description") count=count
            under=ViewFnOnce::from(move || view! {
                <Explained key="tasks" what=tr!("nomenclature.tasks.what") why=tr!("nomenclature.tasks.why")
                    different=tr!("nomenclature.tasks.different") />
                <FilterBar on=on on_clear=clear beside=ViewFnOnce::from(views)>
                    <OfProject value=project />
                    <Show when=move || !on_the_board.get()>
                        <Select label=tr!("tasks.list.allStatuses") choices=statuses.get_value() value=status />
                    </Show>
                </FilterBar>
            })>
            <Show when=move || on_the_board.get() fallback=move || view! { <List looked=looked on=on count=count clear=clear /> }>
                <Board looked=looked count=count />
            </Show>
        </Page>
    }
}

#[component]
fn List(
    looked: Looked,
    on: Signal<Vec<String>>,
    count: RwSignal<Option<usize>>,
    clear: Callback<()>,
) -> impl IntoView {
    let here = Here::using();
    let tasks = looked.tasks(AT_ONCE, None);
    Effect::new(move |_| count.set(tasks.total()));
    let ticked = Selection::default();
    // What one looks at changed: what was ticked before is not in sight.
    Effect::new(move |_| {
        looked.status.track();
        looked.project.track();
        ticked.clear();
    });
    let items = Signal::derive(move || match tasks.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    });
    let ids = Callback::new(move |()| items.read().iter().map(Known::id).collect::<Vec<_>>());
    let (removes, edits) = (
        RwSignal::new(Vec::<Uuid>::new()),
        RwSignal::new(None::<TaskSeen>),
    );
    let row = move |it: TaskListed| view! { <TaskRow it=it tasks=tasks ticked=ticked in_sight=ids edits=edits /> };
    let has_more = Memo::new(move |_| items.read().len() < tasks.total().unwrap_or_default());
    let how_many = move || {
        let (loaded, total) = (items.read().len(), tasks.total().unwrap_or_default());
        if loaded < total {
            tr!("tasks.list.loaded", loaded = loaded, total = total)
        } else {
            trn!("tasks.list.count.one", "tasks.list.count.other", total)
        }
    };
    let every = move || {
        let ids = ids.run(());
        ticked.among(&ids).len() == ids.len()
    };
    let shape = Memo::new(move |_| {
        tasks
            .state
            .with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    });
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=6 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| tasks.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing if !on.read().is_empty() => view! {
            <Empty title=tr!("tasks.list.emptyFilteredTitle") says=tr!("tasks.list.emptyFilteredBody")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=move |_| clear.run(())>{tr!("tasks.actions.clear")}</button>
                }) />
        }
        .into_any(),
        // One is written in a plan.
        Shape::Nothing => {
            let plans = Concept::Plans.at(&here.slug.read());
            view! {
                <Empty title=tr!("tasks.list.emptyPristineTitle") says=tr!("tasks.list.emptyPristineBody")
                    action=ViewFnOnce::from(move || view! {
                        <a class="vw-bouton vw-bouton--primaire" href=plans rel="external">{tr!("tasks.list.openPlans")}</a>
                    }) />
            }
            .into_any()
        }
        Shape::Something => view! {
            <div class="po-list-head">
                <span>{how_many}</span>
                <button type="button" class="po-link" on:click=move |_| ticked.all(&ids.run(()))>
                    {move || if every() { tr!("tasks.actions.deselectAll") } else { tr!("tasks.actions.selectAll") }}
                </button>
            </div>
            <Rows label=tr!("tasks.list.listLabel")><Each of=items row=row /></Rows>
            <Show when=move || has_more.get()><More list=tasks /></Show>
        }
        .into_any(),
    }
    };
    let remove = Callback::new(move |()| removes.set(ticked.among(&ids.run(()))));
    view! {
        {list}
        <TickedBar count=Signal::derive(move || ticked.among(&ids.run(())).len()) selection=ticked on_delete=remove />
        <Show when=move || !removes.read().is_empty()>
            <RemoveAll ids=removes at=at
                title=|n| trn!("tasks.list.bulkTitle.one", "tasks.list.bulkTitle.other", n)
                says=|n| trn!("front.tasks.bulkBody.one", "front.tasks.bulkBody.other", n)
                gone=|n| trn!("tasks.list.deletedMany.one", "tasks.list.deletedMany.other", n)
                on_done=Callback::new(move |()| { ticked.clear(); tasks.again(); }) />
        </Show>
        {move || edits.get().map(|task| view! { <Edit task=task edits=edits on_done=Callback::new(move |()| tasks.again()) /> })}
    }
}

/// The plan of a task, in a line of facts.
#[component]
fn InPlan(id: Uuid, title: String) -> impl IntoView {
    let here = Here::using();
    let says = tr!("tasks.list.planTitle", title = title);
    view! {
        <a class="po-fact po-fact--leads" href=here.one(Concept::Plans, id) rel="external" title=says>
            {icon(Concept::Plans.icon())}<bdi>{title}</bdi>
        </a>
    }
}

#[component]
fn TaskRow(
    it: TaskListed,
    tasks: Paged<TaskListed>,
    ticked: Selection,
    in_sight: Callback<(), Vec<Uuid>>,
    edits: RwSignal<Option<TaskSeen>>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let TaskListed {
        task,
        plan_id,
        plan_title,
    } = it;
    let id = task.id;
    let choose = Callback::new(move |status: TaskStatus| {
        let done = tr!("tasks.toast.statusUpdated");
        change(notices, id, to_status(status.clone()), done, move || {
            tasks.again()
        });
        tasks.amend(id, |it| it.task.status = status);
    });
    let edited = task.clone();
    let delete = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    tasks.again();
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
    let (of, menu_of) = (tr!("tasks.list.select", title = title), title.clone());
    let (says, tone) = (says(&task), task.status.tone());
    let over = task.status == TaskStatus::Completed;
    let when = task.updated_at.unwrap_or(task.created_at);
    view! {
        <Row title=title href=here.one(Concept::Tasks, id) says=says tone=Signal::stored(tone) over=Signal::stored(over)
            leading=ViewFnOnce::from(move || view! { <Tick id=id of=of selection=ticked shown=in_sight /> })
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when.timestamp_millis() /> })
            facts=ViewFnOnce::from(move || view! {
                <StatusChoice status=Signal::stored(task.status) on_choice=choose />
                <Priority of=task.priority />
                <InPlan id=plan_id title=plan_title />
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
fn from_one_to_ten(unsaid: bool) -> Vec<Choice> {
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

/// The tasks by status, side by side. One is moved with the mouse, or by its status.
#[component]
fn Board(looked: Looked, count: RwSignal<Option<usize>>) -> impl IntoView {
    let columns = TaskStatus::ALL.map(|status| {
        let tasks = looked.tasks(IN_A_COLUMN, Some(status.clone()));
        (status, tasks)
    });
    let all = columns.clone().map(|(_, tasks)| tasks);
    Effect::new(move |_| {
        let totals: Option<Vec<usize>> = all.iter().map(Paged::total).collect();
        count.set(totals.map(|totals| totals.iter().sum()));
    });
    let everywhere = columns.clone().map(|(_, tasks)| tasks);
    let again = Callback::new(move |()| {
        for tasks in &everywhere {
            tasks.again();
        }
    });
    let columns = columns.map(|(status, tasks)| {
        view! { <Column status=status tasks=tasks moved=again /> }
    });
    view! { <div class="po-board">{columns}</div> }
}

/// What is carried by the mouse: the task, and nothing else that one could drop here.
const CARRIED: &str = "application/x-po-task";

#[component]
fn Column(status: TaskStatus, tasks: Paged<TaskListed>, moved: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let goes = move |id: Uuid, to: TaskStatus| {
        leptos::task::spawn_local(async move {
            match api::change(Method::PATCH, &at(id), Some(&to_status(to))).await {
                Ok(()) => notices.done(tr!("tasks.toast.statusUpdated")),
                Err(why) => notices.failed(why.said()),
            }
            moved.try_run(());
        });
    };
    let over = RwSignal::new(false);
    let drops = {
        let status = status.clone();
        move |event: web_sys::DragEvent| {
            event.prevent_default();
            over.set(false);
            let carried = event.data_transfer();
            let carried = carried.and_then(|it| it.get_data(CARRIED).ok());
            let is_here = |id: &Uuid| tasks.ids().contains(id);
            let id = carried.and_then(|id| id.parse::<Uuid>().ok());
            if let Some(id) = id.filter(|id| !is_here(id)) {
                goes(id, status.clone());
            }
        }
    };
    let hovers = move |event: web_sys::DragEvent| {
        let carries = event.data_transfer().is_some_and(|it| {
            let kinds = it.types();
            kinds
                .iter()
                .any(|kind| kind.as_string().as_deref() == Some(CARRIED))
        });
        if carries {
            event.prevent_default();
            over.set(true);
        }
    };
    let items = Signal::derive(move || match tasks.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    });
    let has_more = Memo::new(move |_| items.read().len() < tasks.total().unwrap_or_default());
    let card = move |it: TaskListed| view! { <Card it=it goes=Callback::new(move |(id, to)| goes(id, to)) /> };
    let shape = Memo::new(move |_| {
        tasks
            .state
            .with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    });
    let body = move || match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| tasks.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing => view! { <p class="po-low">{tr!("kanban.empty.task")}</p> }.into_any(),
        Shape::Something => view! {
            <ul><Each of=items row=card /></ul>
            <Show when=move || has_more.get()><More list=tasks /></Show>
        }
        .into_any(),
    };
    let word = status.word();
    view! {
        <section class="po-column" class:po-column--over=over aria-label=word
            on:dragover=hovers on:dragleave=move |_| over.set(false) on:drop=drops>
            <h2>{crate::ui::shown(&status)}<span>{move || tasks.total()}</span></h2>
            {body}
        </section>
    }
}

#[component]
fn Card(it: TaskListed, goes: Callback<(Uuid, TaskStatus)>) -> impl IntoView {
    let here = Here::using();
    let TaskListed {
        task,
        plan_id,
        plan_title,
    } = it;
    let id = task.id;
    let carries = move |event: web_sys::DragEvent| {
        if let Some(carried) = event.data_transfer() {
            let _ = carried.set_data(CARRIED, &id.to_string());
            carried.set_effect_allowed("move");
        }
    };
    let choose = Callback::new(move |to: TaskStatus| goes.run((id, to)));
    view! {
        <li class="po-board-card" draggable="true" on:dragstart=carries>
            <a class="po-row-link" href=here.one(Concept::Tasks, id) draggable="false"><bdi>{title_of(&task)}</bdi></a>
            <div class="po-row-facts">
                <StatusChoice status=Signal::stored(task.status) on_choice=choose />
                <Priority of=task.priority />
                <InPlan id=plan_id title=plan_title />
                <Assigned to=task.assigned_to />
            </div>
        </li>
    }
}
