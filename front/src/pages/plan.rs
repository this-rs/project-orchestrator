use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::{use_navigate, use_query_map};
use po_contract::decisions::DecisionNode;
use po_contract::events::EntityType;
use po_contract::objectives::{AddPlanRequest, ObjectiveSeen};
use po_contract::plans::{
    AddConstraintRequest, ConstraintSeen, ConstraintType, CreateTaskRequest, PlanProject, PlanSeen,
    PlanStatus, PlanWhole, TasksDone,
};
use po_contract::tasks::{CommitSeen, TaskSeen, TaskStatus, TaskWhole};
use uuid::Uuid;

use super::conversations::Conversations;
use super::notes::tags_in;
use super::objectives::{LinkObjective, kind_of, objective};
use super::one::{One, Without, named_here};
use super::parts::{AddButton, Commits, LinkCommit, Nothing, filled, sends, takes_away};
use super::plans::{Done, Write, at, delete, stands};
use super::projects::page_of;
use super::relations::{Linked, unlink};
use super::tasks::{Edit, TaskBoard, TaskRow, from_one_to_ten, title_of};
use crate::address::keep;
use crate::api::{self, encoded};
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{self, Concept, in_workspace};
use crate::reading::{Known, Reading, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{
    Action, Choice, Each, Empty, Fact, Facts, Field, Form, ListGroup, ListOrBoard, Priority, Prose,
    RelativeTime, Row, RowMenu, Rows, Section, Select, Status, StatusChoice, TextArea, copied,
    icon, on_the_board, shown, use_notices, words,
};

impl Known for PlanWhole {
    fn id(&self) -> Uuid {
        self.plan.id
    }
}

/// One plan: what it is for, its tasks, and what they are held to.
#[component]
pub fn Plan() -> impl IntoView {
    let (live, id) = (live::using(), named_here());
    let plan = reading(move || {
        for what in [
            EntityType::Plan,
            EntityType::Task,
            EntityType::Step,
            EntityType::Constraint,
            EntityType::Decision,
        ] {
            live.follow(what);
        }
        let at = format!("/api/plans/{}", encoded(&id.read()));
        async move { api::get::<PlanWhole>(&at).await }
    });
    let without = Without {
        not_there: tr!("planDetail.loadFailed"),
        back: Concept::Plans.name(),
        failed: tr!("planDetail.loadFailed"),
    };
    let title = |it: &PlanWhole| it.plan.title.clone();
    let page = move |id, it| view! { <Whole id=id it=it plan=plan /> };
    view! { <One of=plan among=Concept::Plans title=title without=without page=page /> }
}

/// What is open above the page.
#[derive(Debug, Clone, PartialEq)]
enum Doing {
    Itself(PlanSeen),
    ATask,
    AConstraint,
    /// That constraint, again.
    TheConstraint(ConstraintSeen),
    ACommit,
    AnObjective,
}

#[component]
fn Whole(id: Uuid, it: Memo<Option<PlanWhole>>, plan: Reading<PlanWhole>) -> impl IntoView {
    let (here, live, notices) = (Here::using(), live::using(), use_notices());
    let its = Memo::new(move |_| it.read().as_ref().map(|it| it.plan.clone()));
    let tasks = Memo::new(move |_| it.get().map(|it| it.tasks).unwrap_or_default());
    let constraints = Memo::new(move |_| it.get().map(|it| it.constraints).unwrap_or_default());
    let commits = reading(move || {
        live.follow(EntityType::Commit);
        async move { api::get::<Vec<CommitSeen>>(&format!("{}/commits", at(id))).await }
    });

    let title = Signal::derive(move || {
        let its = its.read();
        its.as_ref().map(|it| it.title.clone()).unwrap_or_default()
    });
    let status = Signal::derive(move || {
        let its = its.read();
        its.as_ref()
            .map_or(PlanStatus::Draft, |it| it.status.clone())
    });
    let choose = Callback::new(move |status: PlanStatus| {
        stands(notices, id, status.clone(), move || plan.again());
        plan.amend(move |it| it.plan.status = status);
    });
    let doing = RwSignal::new(None::<Doing>);
    let go = StoredValue::new_local(use_navigate());
    let remove = move || {
        let to = Concept::Plans.at(&here.slug.get_untracked());
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("plans.toast.deleted"));
                    go.try_with_value(|go| go(nav::within(&to), Default::default()));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let opens = move |label, drawing, what: Doing| {
        Action::new(label, drawing, move || doing.set(Some(what.clone())))
    };
    let projects = reading(move || {
        live.follow(EntityType::Plan);
        live.follow(EntityType::Project);
        async move { api::get::<Vec<PlanProject>>(&format!("{}/project", at(id))).await }
    });
    let actions = vec![
        Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
            doing.set(its.get_untracked().map(Doing::Itself))
        }),
        opens(tr!("planDetail.dialog.addTask"), lu::LuPlus, Doing::ATask),
        opens(
            tr!("planDetail.dialog.addConstraint"),
            lu::LuPlus,
            Doing::AConstraint,
        ),
        opens(
            tr!("taskDetail.dialog.linkCommit"),
            lu::LuLink2,
            Doing::ACommit,
        ),
        Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuHash, move || {
            copied(notices, id.to_string(), tr!("siteKnowledge.note.copied"))
        }),
        Action::new(
            tr!("planDetail.header.unlinkAllProjects"),
            lu::LuUnlink,
            move || {
                leptos::task::spawn_local(async move {
                    match api::change(Method::DELETE, &format!("{}/project", at(id)), None::<&()>)
                        .await
                    {
                        Ok(()) => {
                            plan.again();
                            projects.again();
                        }
                        Err(why) => notices.failed(why.said()),
                    }
                });
            },
        )
        .once_sure(
            tr!("planDetail.header.unlinkAllTitle"),
            tr!("planDetail.header.unlinkAllWarning"),
        ),
        delete(remove),
    ];

    let project = Memo::new(move |_| {
        let for_it = its.read().as_ref()?.project_id?;
        projects.ready()?.into_iter().find(|it| it.id == for_it)
    });
    let toward = reading(move || {
        live.follow(EntityType::Milestone);
        live.follow(EntityType::WorkspaceMilestone);
        async move { api::get::<Vec<ObjectiveSeen>>(&format!("{}/objectives", at(id))).await }
    });
    let parents = move || {
        let project = project.get().map(|it| {
            let at = page_of(&here.slug.read(), &it.slug);
            view! { <a class="po-parent" href=at>{icon(Concept::Projects.icon())}<bdi>{it.name}</bdi></a> }
        });
        let toward = toward.ready().unwrap_or_default().into_iter();
        let toward = toward.map(|it| {
            let href = here.leads_to(kind_of(&it), &it.id.to_string());
            view! {
                <a class="po-parent" href=move || href.get()>{icon(Concept::Objectives.icon())}<bdi>{it.title}</bdi></a>
            }
        });
        (project, toward.collect_view())
    };
    // The standalone runner opens the persisted history. It never starts a run by navigation.
    let runs = move || {
        let (says, at) = match status.get() {
            PlanStatus::Approved if !nav::standalone() => (tr!("planDetail.header.run"), "#runner"),
            _ => (tr!("planDetail.header.openRunner"), "/runner"),
        };
        let at = in_workspace(
            nav::standalone(),
            &here.slug.read(),
            &format!("plans/{id}{at}"),
        );
        view! { <a class="vw-bouton vw-bouton--petit" href=at rel="external">{icon(lu::LuPlay)}{says}</a> }
    };
    let done = Signal::derive(move || {
        let tasks = tasks.read();
        let over = |it: &&TaskWhole| it.task.status == TaskStatus::Completed;
        Some(TasksDone {
            total: tasks.len() as u32,
            completed: tasks.iter().filter(over).count() as u32,
        })
    });
    let facts = move || {
        let its = its.get()?;
        Some(view! {
            <Priority of=Some(its.priority) />
            <Done of=done />
            <RelativeTime ms=its.created_at.timestamp_millis() before=tr!("taskDetail.header.created") />
        })
    };
    let description = Memo::new(move |_| {
        let its = its.read();
        let its = its.as_ref();
        its.map(|it| words::under(&it.title, &it.description))
            .unwrap_or_default()
            .to_string()
    });
    let details = move || {
        let its = its.get()?;
        let id = view! { <code>{its.id.to_string()}</code> };
        let made = in_full(&Moment::at(its.created_at.timestamp_millis()));
        let all = [
            (
                tr!("planDetail.details.status"),
                shown(&its.status).into_any(),
            ),
            (
                tr!("planDetail.details.priority"),
                its.priority.to_string().into_any(),
            ),
            (
                tr!("planDetail.details.createdBy"),
                its.created_by.into_any(),
            ),
            (tr!("planDetail.details.created"), made.into_any()),
            (tr!("planDetail.details.id"), id.into_any()),
        ];
        Some(view! { <Facts items=all.into() /> })
    };
    let again = Callback::new(move |()| {
        plan.again();
        projects.again();
    });
    let look_again = Callback::new(move |()| toward.again());
    let goes_toward = move |it: ObjectiveSeen| {
        let at = format!("{}/plans/{id}", super::objectives::at(&it));
        objective(
            it,
            unlink(at, tr!("front.links.objectiveUnlinked"), look_again),
        )
    };
    view! {
        <article class="po-page">
            <header class="po-thing">
                <div class="po-parents">{parents}</div>
                <div>
                    <h1><bdi>{title}</bdi></h1>
                    <div class="po-thing-does">{runs}<RowMenu of=title actions=actions /></div>
                </div>
                <div class="po-row-facts"><StatusChoice status=status on_choice=choose />{facts}</div>
            </header>
            <Show when=move || !description.read().trim().is_empty()>
                <section class="po-card po-said" aria-label=tr!("forms.field.description")><Prose text=description /></section>
            </Show>
            <Tasks id=id tasks=tasks plan=plan on_add=Callback::new(move |()| doing.set(Some(Doing::ATask))) />
            <Constraints constraints=constraints doing=doing again=again />
            <Decisions tasks=tasks />
            <Commits of=at(id) commits=commits nothing=tr!("planDetail.artefacts.noCommits")
                on_link=Callback::new(move |()| doing.set(Some(Doing::ACommit))) />
            <Linked title=Concept::Objectives.name() of=toward.state again=look_again
                nothing=tr!("front.links.noObjectives") row=goes_toward
                action=ViewFnOnce::from(move || view! {
                    <AddButton says=tr!("front.links.linkObjective") on_press=move || doing.set(Some(Doing::AnObjective)) />
                }) />
            <Conversations of="plan" id=id />
            <Section title=tr!("planDetail.details.projects")>
                {move || match projects.get() {
                    crate::reading::Answer::Ready(all) => {
                        let primary = its.read().as_ref().and_then(|p| p.project_id);
                        all.into_iter().map(|p| {
                            if Some(p.id) == primary {
                                format!("{} ({})", p.name, tr!("planDetail.details.primaryProject"))
                            } else { p.name }
                        }).collect::<Vec<_>>().join(", ")
                    },
                    crate::reading::Answer::Failed(why) => why.said(),
                    crate::reading::Answer::Waiting => String::new(),
                }}
            </Section>
            <Section title=tr!("planDetail.details.title")>{details}</Section>
        </article>
        {move || doing.get().map(|what| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { doing.set(None) });
            match what {
                Doing::Itself(it) => view! { <Write plan=it open=open on_done=again /> }.into_any(),
                Doing::ATask => view! { <WriteTask plan=id open=open on_done=again /> }.into_any(),
                Doing::AConstraint => view! { <WriteConstraint plan=id open=open on_done=again /> }.into_any(),
                Doing::TheConstraint(it) => view! { <WriteConstraint plan=id constraint=it open=open on_done=again /> }.into_any(),
                Doing::AnObjective => {
                    let linked = toward.ready().unwrap_or_default();
                    let linked = linked.iter().map(|it| it.id).collect();
                    let asks = move |it: &ObjectiveSeen| {
                        let plan_id = id.to_string();
                        (format!("{}/plans", super::objectives::at(it)), AddPlanRequest { plan_id })
                    };
                    view! { <LinkObjective linked=linked asks=asks open=open on_done=look_again /> }.into_any()
                }
                Doing::ACommit => {
                    let done = Callback::new(move |()| commits.again());
                    view! { <LinkCommit to=at(id) open=open on_done=done /> }.into_any()
                }
            }
        })}
    }
}

// ============================================================================
// Its tasks
// ============================================================================

/// In what order they are told: what goes on, what waits for somebody, what is to be done, and what is over last.
const IN_ORDER: [TaskStatus; 6] = [
    TaskStatus::InProgress,
    TaskStatus::Blocked,
    TaskStatus::Interrupted,
    TaskStatus::Failed,
    TaskStatus::Pending,
    TaskStatus::Completed,
];

#[component]
fn Tasks(
    id: Uuid,
    tasks: Memo<Vec<TaskWhole>>,
    plan: Reading<PlanWhole>,
    on_add: Callback<()>,
) -> impl IntoView {
    let here = Here::using();
    let view = use_query_map().get_untracked().get("view");
    let view = RwSignal::new(view.unwrap_or_default());
    keep([("view", view)]);
    let on_the_board = on_the_board(view);
    let total = Memo::new(move |_| tasks.read().len());
    let edits = RwSignal::new(None::<TaskSeen>);
    let again = Callback::new(move |()| plan.again());

    let row = move |it: TaskWhole| {
        let TaskWhole { task, steps, .. } = it;
        let id = task.id;
        let stands = Callback::new(move |status| {
            plan.amend(|it| {
                if let Some(it) = it.tasks.iter_mut().find(|it| it.task.id == id) {
                    it.task.status = status;
                }
            })
        });
        let over = steps.iter().filter(|step| step.status.is_over()).count();
        let steps = (!steps.is_empty()).then(|| {
            tr!(
                "planDetail.row.stepsCount",
                done = over,
                total = steps.len()
            )
        });
        view! {
            <TaskRow task=task edits=edits stands=stands again=again
                facts=ViewFnOnce::from(move || steps.map(|says| view! { <Fact says=says /> })) />
        }
    };
    let of = move |status: TaskStatus| {
        Memo::new(move |_| {
            let tasks = tasks.read();
            let its = tasks.iter().filter(|it| it.task.status == status);
            its.cloned().collect::<Vec<_>>()
        })
    };
    let groups = move || {
        let group = |status: TaskStatus| {
            let (word, over) = (status.word(), status == TaskStatus::Completed);
            let its = of(status);
            let is_there = Memo::new(move |_| !its.read().is_empty());
            // What is over folds, when there is something else to look at.
            let only = move || its.read().len() == tasks.read().len();
            let count = Signal::derive(move || its.read().len());
            view! {
                <Show when=move || is_there.get()>
                    {if over {
                        view! {
                            <ListGroup title=word.clone() count=count open=Signal::derive(only)><Each of=its row=row /></ListGroup>
                        }.into_any()
                    } else {
                        view! { <ListGroup title=word.clone() count=count><Each of=its row=row /></ListGroup> }.into_any()
                    }}
                </Show>
            }
        };
        IN_ORDER.map(group)
    };
    let views = move || {
        let drawn = move || in_workspace(false, &here.slug.read(), &format!("plans/{id}#graph"));
        view! {
            <div class="po-section-does">
                <Show when=move || total.get() != 0>
                    <ListOrBoard view=view />
                    {(!crate::nav::standalone()).then(|| view! {
                        <a class="po-icon-button" href=drawn rel="external" title=tr!("planDetail.tabs.graph")
                            aria-label=tr!("planDetail.tabs.graph")>{icon(lu::LuGitFork)}</a>
                    })}
                </Show>
                <AddButton says=tr!("planDetail.dialog.addTask") on_press=move || on_add.run(()) />
            </div>
        }
    };
    // The page has said how many there are.
    let counted = RwSignal::new(None);
    let nothing = move || {
        view! {
            <Empty title=tr!("planDetail.tasks.emptyTitle") says=tr!("planDetail.tasks.emptyBody")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=move |_| on_add.run(())>{tr!("planDetail.dialog.addTask")}</button>
                }) />
        }
    };
    let kept = move || vec![("plan_id", id.to_string())];
    view! {
        <Section title=tr!("planDetail.tabs.tasks") count=Signal::derive(move || Some(total.get())) action=ViewFnOnce::from(views)>
            <Show when=move || total.get() != 0 fallback=nothing>
                <Show when=move || on_the_board.get() fallback=groups>
                    <TaskBoard kept=kept count=counted of_one_plan=true />
                </Show>
            </Show>
        </Section>
        {move || edits.get().map(|task| view! { <Edit task=task edits=edits on_done=again /> })}
    }
}

/// A task to write. What is to be done is enough: its title is its first words.
#[component]
fn WriteTask(plan: Uuid, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let new = || RwSignal::new(String::new());
    let (title, description, priority, complexity, tags) = (new(), new(), new(), new(), new());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(description) = filled(description) else {
            return wrong.set(Some(tr!("forms.error.description")));
        };
        let with = CreateTaskRequest {
            title: filled(title),
            description,
            priority: priority.read_untracked().parse().ok(),
            estimated_complexity: complexity.read_untracked().parse().ok(),
            tags: Some(tags_in(&tags.read_untracked())),
            ..Default::default()
        };
        let at = format!("{}/tasks", at(plan));
        sends(with, Method::POST, at, open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("planDetail.toast.taskAdded"));
        });
    };
    view! {
        <Form title=tr!("planDetail.dialog.addTask") save=tr!("ui.create") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.title") hint=tr!("forms.placeholder.taskTitleOptional") value=title autofocus=true />
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.taskDescription") value=description
                error=wrong rows=5 />
            <div class="po-form-pair">
                <Select label=tr!("forms.field.priority") choices=from_one_to_ten(true) value=priority titled=true />
                <Select label=tr!("forms.field.estComplexity") choices=from_one_to_ten(true) value=complexity titled=true />
            </div>
            <Field label=tr!("forms.field.tags") hint=tr!("forms.placeholder.tags") value=tags />
        </Form>
    }
}

// ============================================================================
// What they are held to
// ============================================================================

fn word_of(kind: ConstraintType) -> String {
    match kind {
        ConstraintType::Performance => tr!("forms.constraintType.performance"),
        ConstraintType::Compatibility => tr!("forms.constraintType.compatibility"),
        ConstraintType::Security => tr!("forms.constraintType.security"),
        ConstraintType::Style => tr!("forms.constraintType.style"),
        ConstraintType::Testing => tr!("forms.constraintType.testing"),
        ConstraintType::Other => tr!("forms.other"),
    }
}

#[component]
fn Constraints(
    constraints: Memo<Vec<ConstraintSeen>>,
    doing: RwSignal<Option<Doing>>,
    again: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let row = move |it: ConstraintSeen| {
        let (id, edited) = (it.id, it.clone());
        let remove = move || {
            let done = tr!("planDetail.toast.constraintDeleted");
            takes_away(notices, format!("/api/constraints/{id}"), done, again);
        };
        let actions = vec![
            Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
                doing.set(Some(Doing::TheConstraint(edited.clone())))
            }),
            Action::new(tr!("tasks.actions.delete"), lu::LuTrash2, remove).once_sure(
                tr!("tasks.rows.deleteConstraintTitle"),
                tr!("tasks.rows.deleteConstraintBody"),
            ),
        ];
        let (kind, menu_of) = (word_of(it.constraint_type), it.description.clone());
        let by = it.enforced_by.filter(|it| !it.is_empty());
        view! {
            <Row title=it.description leading=ViewFnOnce::from(|| icon(lu::LuShieldCheck))
                facts=ViewFnOnce::from(move || view! {
                    <Fact says=kind />
                    {by.map(|by| view! { <Fact title=tr!("tasks.rows.enforcedBy", name = by) says=tr!("tasks.rows.by", name = by) /> })}
                })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
        }
    };
    view! {
        <Section title=tr!("planDetail.artefacts.constraints") count=Signal::derive(move || Some(constraints.read().len()))
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("planDetail.artefacts.addConstraint") on_press=move || doing.set(Some(Doing::AConstraint)) />
            })>
            <Show when=move || !constraints.read().is_empty()
                fallback=|| view! { <Nothing says=tr!("planDetail.artefacts.noConstraints") /> }>
                <Rows label=tr!("planDetail.artefacts.constraints")>
                    {move || constraints.get().into_iter().map(row).collect_view()}
                </Rows>
            </Show>
        </Section>
    }
}

/// One to write, or to write again.
#[component]
fn WriteConstraint(
    plan: Uuid,
    #[prop(optional)] constraint: Option<ConstraintSeen>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let was = constraint.as_ref().map(|it| it.id);
    let kind = constraint
        .as_ref()
        .map_or(ConstraintType::Other, |it| it.constraint_type);
    let kind = RwSignal::new(kind.to_string());
    let (says, by) = constraint
        .map(|it| (it.description, it.enforced_by.unwrap_or_default()))
        .unwrap_or_default();
    let (description, by) = (RwSignal::new(says), RwSignal::new(by));
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(description) = filled(description) else {
            return wrong.set(Some(tr!("forms.error.description")));
        };
        let said = AddConstraintRequest {
            constraint_type: kind
                .read_untracked()
                .parse()
                .unwrap_or(ConstraintType::Other),
            description,
            enforced_by: Some(by.read_untracked().trim().to_string()),
        };
        let (method, at) = match was {
            Some(id) => (Method::PATCH, format!("/api/constraints/{id}")),
            None => (Method::POST, format!("{}/constraints", at(plan))),
        };
        sends(said, method, at, open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(match was {
                Some(_) => tr!("front.plans.constraintUpdated"),
                None => tr!("planDetail.toast.constraintAdded"),
            });
        });
    };
    let title = match was {
        Some(_) => tr!("front.plans.editConstraint"),
        None => tr!("planDetail.dialog.addConstraint"),
    };
    let kinds: Vec<Choice> = ConstraintType::ALL
        .map(|it| Choice::new(it.to_string(), word_of(it)))
        .into();
    view! {
        <Form title=title save=tr!("siteKnowledge.note.save") open=open busy=busy on_save=save>
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.constraint") value=description
                error=wrong autofocus=true />
            <div class="po-form-pair">
                <Select label=tr!("forms.field.type") choices=kinds value=kind titled=true />
                <Field label=tr!("front.plans.enforcedBy") hint=tr!("front.plans.enforcedByHint") value=by />
            </div>
        </Form>
    }
}

// ============================================================================
// What was decided for its tasks
// ============================================================================

#[component]
fn Decisions(tasks: Memo<Vec<TaskWhole>>) -> impl IntoView {
    let here = Here::using();
    let decisions = Memo::new(move |_| {
        let tasks = tasks.read();
        let of = |it: &TaskWhole| {
            let task = (it.task.id, title_of(&it.task));
            let with = |decision: &DecisionNode| (decision.clone(), task.clone());
            it.decisions.iter().map(with).collect::<Vec<_>>()
        };
        let mut all: Vec<_> = tasks.iter().flat_map(of).collect();
        all.sort_by_key(|(decision, _)| std::cmp::Reverse(decision.decided_at));
        all
    });
    let row = move |(it, (task, called)): (DecisionNode, (Uuid, String))| {
        let title = super::decisions::title_of(&it);
        let when = it.decided_at.timestamp_millis();
        view! {
            <Row title=title href=here.one(Concept::Decisions, it.id) says=words::gist(&it.rationale)
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
                facts=ViewFnOnce::from(move || view! {
                    {shown(&it.status)}
                    <a class="po-fact po-fact--leads" href=here.one(Concept::Tasks, task)>
                        {icon(Concept::Tasks.icon())}<bdi>{called}</bdi>
                    </a>
                }) />
        }
    };
    view! {
        <Section title=tr!("planDetail.artefacts.decisions") count=Signal::derive(move || Some(decisions.read().len()))>
            <Show when=move || !decisions.read().is_empty()
                fallback=|| view! { <Nothing says=tr!("planDetail.artefacts.noDecisions") /> }>
                <Rows label=tr!("planDetail.artefacts.decisions")>
                    {move || decisions.get().into_iter().map(row).collect_view()}
                </Rows>
            </Show>
        </Section>
    }
}
