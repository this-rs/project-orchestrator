use std::collections::HashMap;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::objectives::{
    CreateMilestoneRequest, CreateWorkspaceMilestoneRequest, MilestoneStatus, ObjectiveSeen,
    UpdateMilestoneRequest,
};
use serde::Serialize;
use uuid::Uuid;

use super::notes::{tags_in, with_all};
use super::parts::{AddButton, Due, Nothing, a_day, day_of, filled, sends, the_day_said};
use super::plans::{Counted, Done, how_far, of_it};
use super::relations::LinkOne;
use crate::address::{keep, settle};
use crate::api::{self, encoded};
use crate::nav::Concept;
use crate::reading::{Answer, Known, Paged, Shape, reading};
use crate::shell::{Here, all_of, listed_at};
use crate::ui::{
    Action, Choice, Each, Empty, Explained, Fact, Field, FilterBar, Form, ListOrBoard, Listing,
    Notices, OnBoard, Page, RemoveAll, Row, RowMenu, Rows, RowsToCome, Section, Select, Selection,
    Status, StatusChoice, TextArea, Tick, TryAgain, board, icon, on_the_board, shown, use_notices,
    words,
};
use crate::{tr, trn};

/// How many are read at once: in the list, and in a column of the board.
const AT_ONCE: usize = 50;
const IN_A_COLUMN: usize = 20;
/// The filter that keeps everything.
const ALL: &str = "";
/// The filter that keeps those of the whole workspace. The others are the id of a project.
const WORKSPACE: &str = "workspace";

impl Known for ObjectiveSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

/// Where one is, on the server: those of a workspace are not kept with those of a project.
pub fn at(it: &ObjectiveSeen) -> String {
    match it.project_id {
        Some(_) => format!("/api/milestones/{}", it.id),
        None => format!("/api/workspace-milestones/{}", it.id),
    }
}

/// What one is called on the wire.
pub fn kind_of(it: &ObjectiveSeen) -> &'static str {
    match it.project_id {
        Some(_) => "milestone",
        None => "workspace_milestone",
    }
}

/// An objective that a plan or a task works toward.
pub fn objective(it: ObjectiveSeen, unlink: Action) -> impl IntoView {
    let href = Here::using().leads_to(kind_of(&it), &it.id.to_string());
    let (over, menu_of) = (it.status.is_over(), it.title.clone());
    let (status, due) = (it.status, it.target_date);
    view! {
        <Row title=it.title href=href over=Signal::stored(over)
            facts=ViewFnOnce::from(move || view! {
                {shown(&status)}
                {due.map(|due| view! { <Due at=due over=over /> })}
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![unlink] /> }) />
    }
}

/// An objective of the workspace, that a plan or a task will work toward.
#[component]
pub fn LinkObjective<B: Serialize + 'static>(
    /// Those that it already works toward.
    linked: Vec<Uuid>,
    /// Where the link is asked for, and how.
    asks: impl Fn(&ObjectiveSeen) -> (String, B) + Copy + Send + Sync + 'static,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let here = Here::using();
    let all = reading(move || {
        let at = format!("/api/workspaces/{}/objectives", encoded(&here.slug.read()));
        async move { all_of::<ObjectiveSeen>(&at, &[]).await }
    });
    let named = |it: &ObjectiveSeen| format!("{} — {}", it.title, it.status.word());
    view! {
        <LinkOne title=tr!("front.links.linkObjective") save=tr!("taskDetail.dialog.link")
            label=tr!("front.links.objective") among=all known=linked named=named asks=asks
            done=tr!("front.links.objectiveLinked") open=open on_done=on_done />
    }
}

fn to_status(status: MilestoneStatus) -> UpdateMilestoneRequest {
    UpdateMilestoneRequest {
        status: Some(status),
        ..Default::default()
    }
}

impl OnBoard for ObjectiveSeen {
    type Status = MilestoneStatus;
    type Change = UpdateMilestoneRequest;
    const CARRIED: &'static str = "application/x-po-objective";

    fn at(&self) -> String {
        at(self)
    }

    fn to(status: MilestoneStatus) -> UpdateMilestoneRequest {
        to_status(status)
    }
}

/// Another status, shown at once. `then` is called once the server knows it: what it dates is read again.
pub fn stands(
    notices: Notices,
    at: String,
    status: MilestoneStatus,
    then: impl FnOnce() + 'static,
) {
    leptos::task::spawn_local(async move {
        match api::change(Method::PATCH, &at, Some(&to_status(status))).await {
            Ok(()) => notices.done(tr!("tasks.toast.statusUpdated")),
            Err(why) => notices.failed(why.said()),
        }
        then();
    });
}

/// Removes one, once one is sure.
pub fn delete(run: impl Fn() + Send + Sync + 'static) -> Action {
    Action::new(tr!("tasks.actions.delete"), lu::LuTrash2, run).once_sure(
        tr!("front.objectives.deleteTitle"),
        tr!("front.objectives.deleteBody"),
    )
}

/// How far those that are shown are, by their tasks: those of the workspace, and those of its projects.
#[derive(Clone, Copy)]
pub struct HowFar([(&'static str, Counted); 2]);

impl HowFar {
    pub fn of(shown: impl Fn() -> Vec<ObjectiveSeen> + Copy + Send + Sync + 'static) -> Self {
        Self(["milestone", "workspace_milestone"].map(|kind| {
            let ids = Memo::new(move |_| {
                let shown = shown().into_iter().filter(|it| kind_of(it) == kind);
                shown.map(|it| it.id).collect::<Vec<_>>()
            });
            (kind, how_far(kind, move || ids.get()))
        }))
    }

    pub fn done(self, it: &ObjectiveSeen) -> impl IntoView + use<> {
        let (kind, id) = (kind_of(it), it.id);
        let its = self.0.into_iter().find(|(of, _)| *of == kind);
        its.map(|(_, all)| view! { <Done of=of_it(all, id) /> })
    }
}

/// The objectives of the workspace and of its projects, in the order that they come, page by page.
pub fn objectives(
    at_once: usize,
    kept: impl Fn() -> Vec<(&'static str, String)> + 'static,
) -> Paged<ObjectiveSeen> {
    let here = Here::using();
    let what = vec![EntityType::Milestone, EntityType::WorkspaceMilestone];
    listed_at(at_once, what, move || {
        let slug = encoded(&here.slug.read());
        (format!("/api/workspaces/{slug}/objectives"), kept())
    })
}

/// Whose objectives one looks at, as the server is asked.
fn whose(value: &str) -> (&'static str, String) {
    match value {
        WORKSPACE => ("of", WORKSPACE.to_string()),
        project => ("project_id", project.to_string()),
    }
}

/// The whole workspace, then its projects.
fn whose_choices(here: Here) -> Vec<Choice> {
    let whole = Choice::new(WORKSPACE, tr!("front.objectives.wholeWorkspace"));
    let known = here.projects.ready().unwrap_or_default().into_iter();
    let known = known.map(|it| Choice::new(it.id.to_string(), it.name));
    std::iter::once(whole).chain(known).collect()
}

/// Whose it is, in a line of facts: a project, or the whole workspace.
#[component]
pub fn Whose(project: Option<Uuid>) -> impl IntoView {
    let here = Here::using();
    move || {
        let (drawing, name) = match project {
            Some(id) => (
                Concept::Projects.icon(),
                here.project_named(&id.to_string())?,
            ),
            None => (lu::LuLayers, tr!("front.objectives.wholeWorkspace")),
        };
        Some(view! { <Fact drawing=drawing says=name /> })
    }
}

#[component]
pub fn Objectives() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, status, of, view) = (kept("q"), kept("status"), kept("of"), kept("view"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([
        ("q", looked_for),
        ("status", status),
        ("of", of),
        ("view", view),
    ]);
    let on_the_board = on_the_board(view);

    let statuses = MilestoneStatus::ALL.map(|it| Choice::new(it.to_string(), it.word()));
    let statuses = with_all(tr!("plans.allStatuses"), statuses);
    let choices =
        Signal::derive(move || with_all(tr!("front.objectives.all"), whose_choices(here)));
    let on = {
        let statuses = statuses.clone();
        Signal::derive(move || {
            let chosen = |all: &[Choice], value: &str| {
                let known = all
                    .iter()
                    .find(|it| !value.is_empty() && it.value == *value);
                known.map(|it| it.label.clone())
            };
            // The board has a column for each status.
            let status = chosen(&statuses, &status.read()).filter(|_| !on_the_board.get());
            let of = chosen(&choices.read(), &of.read());
            of.into_iter().chain(status).collect::<Vec<_>>()
        })
    };
    let clear = Callback::new(move |()| {
        for filter in [status, of] {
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
            whose(&of.read()),
        ]
    };
    let (count, writes) = (RwSignal::new(None), RwSignal::new(false));
    let write = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| writes.set(true)>
                {icon(lu::LuPlus)}{tr!("projects.workspace.addObjective")}
            </button>
        }
    };
    let nothing = ViewFn::from(move || {
        if looked_for.read().trim().is_empty() && on.read().is_empty() {
            return view! {
                <Empty title=tr!("projects.workspace.noObjectives") says=tr!("nomenclature.objectives.why") action=ViewFnOnce::from(write) />
            }
            .into_any();
        }
        view! {
            <Empty title=tr!("front.objectives.noMatchTitle") says=tr!("front.objectives.noMatchBody")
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
    // One that is new is for whom one looks at.
    let for_whom = move || Some(of.get_untracked()).filter(|it| !it.is_empty());
    view! {
        <Page title=Concept::Objectives.name() says=tr!("projects.workspace.objectivesDescription") count=count action=ViewFnOnce::from(write)
            under=ViewFnOnce::from(move || view! {
                <Explained key="objectives" what=tr!("nomenclature.objectives.what") why=tr!("nomenclature.objectives.why")
                    different=tr!("nomenclature.objectives.different") />
                <FilterBar words=typed hint=tr!("front.objectives.search") on=on on_clear=clear
                    beside=ViewFnOnce::from(move || view! { <ListOrBoard view=view /> })>
                    <Select label=tr!("front.objectives.all") choices=choices value=of />
                    <Show when=move || !on_the_board.get()>
                        <Select label=tr!("plans.allStatuses") choices=statuses.get_value() value=status />
                    </Show>
                </FilterBar>
            })>
            <Show when=move || on_the_board.get() fallback=list>
                <Board through=through count=count />
            </Show>
        </Page>
        <Show when=move || writes.get()>
            <Write for_whom=for_whom().unwrap_or_else(|| WORKSPACE.to_string()) open=writes on_done=Callback::new(|()| {}) />
        </Show>
    }
}

#[component]
fn Board(
    through: impl Fn() -> Vec<(&'static str, String)> + Copy + 'static,
    count: RwSignal<Option<usize>>,
) -> impl IntoView {
    let here = Here::using();
    let read = move |status: MilestoneStatus| {
        let status = status.to_string();
        objectives(IN_A_COLUMN, move || {
            let mut kept = through();
            kept.push(("status", status.clone()));
            kept
        })
    };
    let card = move |it: ObjectiveSeen, moves| {
        let over = it.status.is_over();
        let href = here.leads_to(kind_of(&it), &it.id.to_string());
        view! {
            <a class="po-row-link" href=move || href.get() draggable="false"><bdi>{it.title}</bdi></a>
            <div class="po-row-facts">
                <StatusChoice status=Signal::stored(it.status) on_choice=moves />
                {it.target_date.map(|due| view! { <Due at=due over=over /> })}
                <Whose project=it.project_id />
            </div>
        }
    };
    board(read, count, tr!("projects.workspace.noObjectives"), card)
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
    let all = objectives(AT_ONCE, kept);
    Effect::new(move |_| count.set(all.total()));
    let done = HowFar::of(move || shown_in(all));
    let ticked = Selection::default();
    // What one looks at changed: what was ticked before is not in sight.
    Effect::new(move |_| {
        let _ = kept();
        ticked.clear();
    });
    let (removes, edits) = (
        RwSignal::new(Vec::<Uuid>::new()),
        RwSignal::new(None::<ObjectiveSeen>),
    );
    // Where those that are to be removed are: each leaves the list as it goes.
    let places = StoredValue::new(HashMap::<Uuid, String>::new());
    let remove = Callback::new(move |ids: Vec<Uuid>| {
        let known = ids.iter().filter_map(|id| all.one(*id));
        places.set_value(known.map(|it| (it.id, at(&it))).collect());
        removes.set(ids);
    });
    let place = move |id| places.with_value(|all| all.get(&id).cloned().unwrap_or_default());
    let row = move |it: ObjectiveSeen| {
        let (id, project) = (it.id, it.project_id);
        let of = tr!("plans.selectPlan", title = it.title);
        let in_sight = Callback::new(move |()| all.ids());
        view! {
            <ObjectiveRow it=it among=all done=done edits=edits
                leading=ViewFnOnce::from(move || view! { <Tick id=id of=of selection=ticked shown=in_sight /> })
                facts=ViewFnOnce::from(move || view! { <Whose project=project /> }) />
        }
    };
    let how_many = |shown: usize, total: usize| {
        if shown < total {
            tr!("front.objectives.loaded", loaded = shown, total = total)
        } else {
            trn!(
                "front.objectives.count.one",
                "front.objectives.count.other",
                total
            )
        }
    };
    view! {
        <Listing list=all ticked=ticked label=Concept::Objectives.name() how_many=how_many nothing=nothing row=row on_delete=remove />
        <Show when=move || !removes.read().is_empty()>
            <RemoveAll ids=removes at=place
                title=|n| trn!("front.objectives.bulkTitle.one", "front.objectives.bulkTitle.other", n)
                says=|n| trn!("front.objectives.bulkBody.one", "front.objectives.bulkBody.other", n)
                gone=|n| trn!("front.objectives.deletedMany.one", "front.objectives.deletedMany.other", n)
                on_done=Callback::new(move |()| { ticked.clear(); all.again(); }) />
        </Show>
        <Edits edits=edits all=all />
    }
}

fn shown_in(all: Paged<ObjectiveSeen>) -> Vec<ObjectiveSeen> {
    match all.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    }
}

/// The one of a list that is written again.
#[component]
fn Edits(edits: RwSignal<Option<ObjectiveSeen>>, all: Paged<ObjectiveSeen>) -> impl IntoView {
    move || {
        edits.get().map(|it| {
            let open = RwSignal::new(true);
            Effect::new(move |_| {
                if !open.get() {
                    edits.set(None);
                }
            });
            view! { <Write objective=it open=open on_done=Callback::new(move |()| all.again()) /> }
        })
    }
}

/// The objectives of a project, on its page.
#[component]
pub fn ObjectivesOf(project: Uuid) -> impl IntoView {
    let project = project.to_string();
    let for_whom = project.clone();
    let all = objectives(AT_ONCE, move || vec![("project_id", project.clone())]);
    let items = Signal::derive(move || shown_in(all));
    let done = HowFar::of(move || items.get());
    let (writes, edits) = (RwSignal::new(false), RwSignal::new(None::<ObjectiveSeen>));
    let shape = Memo::new(move |_| {
        let state = all.state;
        state.with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    });
    let row =
        move |it: ObjectiveSeen| view! { <ObjectiveRow it=it among=all done=done edits=edits /> };
    let body = move || match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=1 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| all.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing => {
            view! { <Nothing says=tr!("projects.workspace.noObjectives") /> }.into_any()
        }
        Shape::Something => view! {
            <Rows label=Concept::Objectives.name()><Each of=items row=row /></Rows>
        }
        .into_any(),
    };
    view! {
        <Section title=Concept::Objectives.name() count=Signal::derive(move || all.total())
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("projects.workspace.addObjective") on_press=move || writes.set(true) />
            })>{body}</Section>
        <Show when=move || writes.get()>
            <Write for_whom=for_whom.clone() open=writes on_done=Callback::new(move |()| all.again()) />
        </Show>
        <Edits edits=edits all=all />
    }
}

#[component]
fn ObjectiveRow(
    it: ObjectiveSeen,
    among: Paged<ObjectiveSeen>,
    done: HowFar,
    edits: RwSignal<Option<ObjectiveSeen>>,
    #[prop(optional, into)] leading: ViewFnOnce,
    /// What is known of it in this list, after when it is due.
    #[prop(optional, into)]
    facts: ViewFnOnce,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let (id, place) = (it.id, at(&it));
    let choose = {
        let place = place.clone();
        Callback::new(move |status: MilestoneStatus| {
            stands(notices, place.clone(), status.clone(), move || {
                among.again()
            });
            among.amend(id, |it| it.status = status);
        })
    };
    let remove = move || {
        let place = place.clone();
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &place, None::<&()>).await {
                Ok(()) => {
                    among.again();
                    notices.done(tr!("front.objectives.deleted"));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let edited = it.clone();
    let actions = vec![
        Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
            edits.set(Some(edited.clone()))
        }),
        delete(remove),
    ];
    let how_far = done.done(&it);
    let (menu_of, over, due) = (it.title.clone(), it.status.is_over(), it.target_date);
    let says = it.description.as_deref().map(words::gist);
    view! {
        <Row title=it.title.clone() href=here.leads_to(kind_of(&it), &id.to_string()) says=says.unwrap_or_default()
            over=Signal::stored(over) leading=leading
            facts=ViewFnOnce::from(move || view! {
                <StatusChoice status=Signal::stored(it.status) on_choice=choose />
                {how_far}
                {due.map(|due| view! { <Due at=due over=over /> })}
                {facts.run()}
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

/// One to write, or to write again. One that is new is for the whole workspace, or for a project.
#[component]
pub fn Write(
    #[prop(optional)] objective: Option<ObjectiveSeen>,
    /// The project that a new one is for, or [`WORKSPACE`], until one says another.
    #[prop(optional, into)]
    for_whom: String,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let was = objective.as_ref().map(at);
    let is_new = was.is_none();
    let for_whom = RwSignal::new(for_whom);
    let whole = Memo::new(move |_| *for_whom.read() == WORKSPACE);
    let due = objective.as_ref().and_then(|it| it.target_date);
    let due = RwSignal::new(due.as_ref().map(day_of).unwrap_or_default());
    let (title, description) = match objective {
        Some(it) => (it.title, it.description.unwrap_or_default()),
        None => Default::default(),
    };
    let (title, description) = (RwSignal::new(title), RwSignal::new(description));
    let tags = RwSignal::new(String::new());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(title) = filled(title) else {
            return wrong.set(Some(tr!("forms.error.title")));
        };
        let due = due.read_untracked();
        let done = move |says: String| {
            move || {
                on_done.try_run(());
                notices.done(says);
            }
        };
        if let Some(at) = was.clone() {
            let changed = UpdateMilestoneRequest {
                title: Some(title),
                description: Some(description.read_untracked().trim().to_string()),
                target_date: the_day_said(&due),
                ..Default::default()
            };
            let done = done(tr!("front.objectives.updated"));
            return sends(changed, Method::PATCH, at, open, busy, wrong, done);
        }
        let done = done(tr!("projects.workspace.objectiveAdded"));
        let (description, target_date) = (filled(description), a_day(&due));
        if whole.get_untracked() {
            let to = encoded(&here.slug.read_untracked());
            let to = format!("/api/workspaces/{to}/milestones");
            let new = CreateWorkspaceMilestoneRequest {
                title,
                description,
                target_date,
                tags: tags_in(&tags.read_untracked()),
            };
            return sends(new, Method::POST, to, open, busy, wrong, done);
        }
        let to = format!("/api/projects/{}/milestones", for_whom.read_untracked());
        let new = CreateMilestoneRequest {
            title,
            description,
            target_date,
        };
        sends(new, Method::POST, to, open, busy, wrong, done);
    };
    let (called, saves) = match is_new {
        false => (tr!("front.objectives.edit"), tr!("siteKnowledge.note.save")),
        true => (tr!("projects.workspace.addObjective"), tr!("ui.create")),
    };
    let choices = Signal::derive(move || whose_choices(here));
    view! {
        <Form title=called save=saves open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.title") value=title error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.optionalDescription") value=description />
            <Field label=tr!("forms.field.targetDate") kind="date" value=due />
            {is_new.then(|| view! {
                <Select label=tr!("forms.field.project") choices=choices value=for_whom titled=true />
                <Show when=move || whole.get()>
                    <Field label=tr!("forms.field.tags") hint=tr!("forms.placeholder.tags") value=tags />
                </Show>
            })}
        </Form>
    }
}
