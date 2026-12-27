use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::decisions::DecisionNode;
use po_contract::events::EntityType;
use po_contract::feedback::{CreateFeedbackRequest, FeedbackTarget};
use po_contract::tasks::{
    AddDependenciesRequest, AddStepRequest, CommitSeen, CreateDecisionRequest, ModelAlias,
    SetTaskExecutionProjectRequest, StepSeen, StepStatus, TaskExecutionProject, TaskListed,
    TaskPlace, TaskSeen, TaskStatus, TaskWhole, UpdateStepRequest, UpdateTaskRequest, WorkedOn,
};
use uuid::Uuid;

use super::conversations::Conversations;
use super::notes::with_all;
use super::one::{One, Without, named_here};
use super::parts::{AddButton, Commits, LinkCommit, Nothing, filled, sends};
use super::tasks::{Assigned, Edit, at, change, title_of, to_status};
use crate::api::{self, encoded, with_query};
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{self, Concept, in_workspace};
use crate::reading::{Answer, Known, Reading, reading};
use crate::shell::{Here, PageOf};
use crate::tr;
use crate::ui::{
    Action, Choice, Fact, Facts, Field, Form, Priority, Prose, RelativeTime, Row, RowMenu, Rows,
    RowsToCome, Section, Select, Status, StatusChoice, TextArea, Tone, TryAgain, copied, icon,
    shown, use_notices, words,
};

impl Known for TaskWhole {
    fn id(&self) -> Uuid {
        self.task.id
    }
}

/// One task: what is to be done, how far it is, and what it waits for.
#[component]
pub fn Task() -> impl IntoView {
    let (live, id) = (live::using(), named_here());
    let task = reading(move || {
        for what in [EntityType::Task, EntityType::Step, EntityType::Decision] {
            live.follow(what);
        }
        let at = format!("/api/tasks/{}", encoded(&id.read()));
        async move { api::get::<TaskWhole>(&at).await }
    });
    let without = Without {
        not_there: tr!("taskDetail.loadFailed"),
        back: Concept::Tasks.name(),
        failed: tr!("taskDetail.loadFailed"),
    };
    let title = |it: &TaskWhole| title_of(&it.task);
    let page = move |id, it| view! { <Whole id=id it=it task=task /> };
    view! { <One of=task among=Concept::Tasks title=title without=without page=page /> }
}

/// What is open above the page.
#[derive(Debug, Clone, PartialEq)]
enum Doing {
    AStep,
    /// That step, again.
    TheStep(StepSeen),
    ADecision,
    ADependency,
    ACommit,
}

#[component]
fn Whole(id: Uuid, it: Memo<Option<TaskWhole>>, task: Reading<TaskWhole>) -> impl IntoView {
    let (here, live, notices) = (Here::using(), live::using(), use_notices());
    let its = Memo::new(move |_| it.read().as_ref().map(|it| it.task.clone()));
    let steps = Memo::new(move |_| {
        let mut steps = it.get().map(|it| it.steps).unwrap_or_default();
        steps.sort_by_key(|step| step.order);
        steps
    });
    let place = reading(move || {
        live.follow(EntityType::Task);
        live.follow(EntityType::Plan);
        async move { api::get::<TaskPlace>(&format!("{}/plan", at(id))).await }
    });
    let waits = reading(move || {
        live.follow(EntityType::Task);
        async move { api::get::<Vec<TaskSeen>>(&format!("{}/blockers", at(id))).await }
    });
    let waited = reading(move || {
        live.follow(EntityType::Task);
        async move { api::get::<Vec<TaskSeen>>(&format!("{}/blocking", at(id))).await }
    });
    let commits = reading(move || {
        live.follow(EntityType::Commit);
        async move { api::get::<Vec<CommitSeen>>(&format!("{}/commits", at(id))).await }
    });

    let title = Signal::derive(move || its.read().as_ref().map(title_of).unwrap_or_default());
    let status = Signal::derive(move || {
        let its = its.read();
        its.as_ref()
            .map_or(TaskStatus::Pending, |it| it.status.clone())
    });
    let choose = Callback::new(move |status: TaskStatus| {
        let done = tr!("tasks.toast.statusUpdated");
        change(notices, id, to_status(status.clone()), done, move || {
            task.again()
        });
        task.amend(move |it| it.task.status = status);
    });
    let (edits, doing) = (
        RwSignal::new(None::<TaskSeen>),
        RwSignal::new(None::<Doing>),
    );
    let go = StoredValue::new_local(use_navigate());
    let delete = move || {
        let to = Concept::Tasks.at(&here.slug.get_untracked());
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("tasks.list.deleted"));
                    go.try_with_value(|go| go(nav::within(&to), Default::default()));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let opens = move |label, drawing, what: Doing| {
        Action::new(label, drawing, move || doing.set(Some(what.clone())))
    };
    let actions = vec![
        Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
            edits.set(its.get_untracked())
        }),
        opens(tr!("taskDetail.dialog.addStep"), lu::LuPlus, Doing::AStep),
        opens(
            tr!("taskDetail.dialog.addDecision"),
            lu::LuPlus,
            Doing::ADecision,
        ),
        opens(
            tr!("taskDetail.dialog.addDependency"),
            lu::LuPlus,
            Doing::ADependency,
        ),
        opens(
            tr!("taskDetail.dialog.linkCommit"),
            lu::LuLink2,
            Doing::ACommit,
        ),
        Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuHash, move || {
            copied(notices, id.to_string(), tr!("siteKnowledge.note.copied"))
        }),
        Action::new(tr!("tasks.actions.delete"), lu::LuTrash2, delete).once_sure(
            tr!("tasks.list.deleteTitle"),
            crate::trn!("front.tasks.bulkBody.one", "front.tasks.bulkBody.other", 1),
        ),
    ];

    // Where it is: its project, then its plan.
    let parents = move || {
        let TaskPlace {
            plan_id,
            plan_title,
            project,
            ..
        } = place.ready()?;
        let slug = here.slug.get();
        let project = project.map(|it| {
            let at = in_workspace(false, &slug, &format!("projects/{}", encoded(&it.slug)));
            view! { <a class="po-parent" href=at rel="external">{icon(Concept::Projects.icon())}<bdi>{it.name}</bdi></a> }
        });
        let plan = Concept::Plans.one_at(&slug, &plan_id.to_string());
        Some(view! {
            {project}
            <a class="po-parent" href=plan>{icon(Concept::Plans.icon())}<bdi>{plan_title}</bdi></a>
        })
    };
    let facts = move || {
        let its = its.get()?;
        let (done, total) = steps.with(|steps| {
            let done = steps.iter().filter(|step| step.status.is_over()).count();
            (done, steps.len())
        });
        let (when, before) = match its.updated_at {
            Some(at) => (at, tr!("taskDetail.header.updated")),
            None => (its.created_at, tr!("taskDetail.header.created")),
        };
        Some(view! {
            <Priority of=its.priority />
            <Assigned to=its.assigned_to />
            {(total > 0).then(|| view! { <Fact says=tr!("taskDetail.header.stepsCount", done = done, total = total) /> })}
            {complexity(its.estimated_complexity, its.actual_complexity).map(|says| view! { <Fact says=says /> })}
            <RelativeTime ms=when.timestamp_millis() before=before />
            {its.tags.into_iter().map(|tag| view! { <bdi class="po-tag">"#"{tag}</bdi> }).collect_view()}
        })
    };
    // What it says, when that is not its title already.
    let description = Memo::new(move |_| {
        let its = its.read();
        let its = its.as_ref();
        its.map(|it| match &it.title {
            Some(title) if !title.trim().is_empty() => words::under(title, &it.description),
            _ => words::body(&it.description),
        })
        .unwrap_or_default()
        .to_string()
    });
    let stopped = move || {
        let its = its.read();
        let its = its.as_ref()?;
        let why = its.interrupted_reason.clone();
        let why = why.filter(|_| its.status == TaskStatus::Interrupted)?;
        Some(
            view! { <p class="po-notice po-tone--warning">{icon(lu::LuCirclePause)}<bdi>{why}</bdi></p> },
        )
    };
    let criteria = Memo::new(move |_| {
        its.get()
            .map(|it| it.acceptance_criteria)
            .unwrap_or_default()
    });
    let files = Memo::new(move |_| its.get().map(|it| it.affected_files).unwrap_or_default());
    let decisions = Memo::new(move |_| it.get().map(|it| it.decisions).unwrap_or_default());
    let again = Callback::new(move |()| task.again());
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
            {stopped}
            <Show when=move || !description.read().trim().is_empty()>
                <section class="po-card po-said" aria-label=tr!("forms.field.description")><Prose text=description /></section>
            </Show>

            <Show when=move || status.read() == TaskStatus::Completed><Verdict id=id /></Show>
            <Steps steps=steps task=task doing=doing />
            <Show when=move || !criteria.read().is_empty()>
                <Section title=tr!("taskDetail.acceptance") count=Signal::derive(move || Some(criteria.read().len()))>
                    <ul class="po-card po-list">
                        {move || criteria.get().into_iter().map(|it| view! { <li><bdi>{it}</bdi></li> }).collect_view()}
                    </ul>
                </Section>
            </Show>
            <Show when=move || !files.read().is_empty()>
                <Section title=tr!("taskDetail.affectedFiles") count=Signal::derive(move || Some(files.read().len()))>
                    <Rows label=tr!("taskDetail.affectedFiles")>
                        {move || files.get().into_iter().map(|file| {
                            let leads = here.leads_to("file", &file);
                            view! { <Row title=file href=leads leading=ViewFnOnce::from(|| icon(lu::LuFileCode)) /> }
                        }).collect_view()}
                    </Rows>
                </Section>
            </Show>
            <Others of=waits title=tr!("taskDetail.dependencies.blockedBy") nothing=tr!("taskDetail.dependencies.noBlockers")
                waits=id action=ViewFnOnce::from(move || view! {
                    <AddButton says=tr!("taskDetail.dependencies.addDependency") on_press=move || doing.set(Some(Doing::ADependency)) />
                }) />
            <Others of=waited title=tr!("taskDetail.dependencies.blocking") nothing=tr!("taskDetail.dependencies.notBlocking") />
            <Decisions decisions=decisions on_add=Callback::new(move |()| doing.set(Some(Doing::ADecision))) />
            <Commits commits=commits nothing=tr!("taskDetail.commits.none") on_link=Callback::new(move |()| doing.set(Some(Doing::ACommit))) />
            <Talks id=id />
            <Conversations of="task" id=id />
            <Section title=tr!("taskDetail.details.title")>
                {move || its.get().map(|its| view! { <Facts items=details(its) /> })}
                <ExecutionProject id=id status=status on_done=Callback::new(move |()| place.again()) />
                <Model id=id its=its />
            </Section>
        </article>
        {move || edits.get().map(|its| view! { <Edit task=its edits=edits on_done=again /> })}
        {move || doing.get().map(|what| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { doing.set(None) });
            match what {
                Doing::AStep => view! { <WriteStep task=id open=open on_done=again /> }.into_any(),
                Doing::TheStep(step) => view! { <WriteStep task=id step=step open=open on_done=again /> }.into_any(),
                Doing::ADecision => view! { <WriteDecision task=id open=open on_done=again /> }.into_any(),
                Doing::ACommit => {
                    let done = Callback::new(move |()| commits.again());
                    view! { <LinkCommit to=at(id) open=open on_done=done /> }.into_any()
                }
                Doing::ADependency => {
                    // Neither those that it waits for already, nor those that wait for it.
                    let mut known = it.get_untracked().map(|it| it.depends_on).unwrap_or_default();
                    known.extend(waited.ready().unwrap_or_default().iter().map(|other| other.id));
                    let plan = place.ready().map(|it| it.plan_id);
                    let done = Callback::new(move |()| { waits.again(); task.again(); });
                    view! { <WaitFor task=id plan=plan known=known open=open on_done=done /> }.into_any()
                }
            }
        })}
    }
}

fn complexity(estimated: Option<u32>, actual: Option<u32>) -> Option<String> {
    let estimated = estimated.map(|n| n.to_string());
    let or_not = estimated.clone().unwrap_or_else(|| "–".to_string());
    match (estimated, actual) {
        (_, Some(actual)) => Some(tr!(
            "taskDetail.header.complexityActual",
            estimated = or_not,
            actual = actual
        )),
        (Some(estimated), None) => Some(tr!("taskDetail.header.complexity", estimated = estimated)),
        (None, None) => None,
    }
}

fn details(its: TaskSeen) -> Vec<(String, AnyView)> {
    let when = |ms: Option<i64>| ms.map(|ms| in_full(&Moment::at(ms)).into_any());
    let id = view! { <code>{its.id.to_string()}</code> };
    let number = |n: Option<u32>| n.map(|n| n.to_string().into_any());
    let all = [
        (
            tr!("taskDetail.details.status"),
            Some(shown(&its.status).into_any()),
        ),
        (
            tr!("taskDetail.details.priority"),
            its.priority.map(|n| n.to_string().into_any()),
        ),
        (
            tr!("taskDetail.details.assignedTo"),
            its.assigned_to.map(IntoAny::into_any),
        ),
        (
            tr!("taskDetail.details.estComplexity"),
            number(its.estimated_complexity),
        ),
        (
            tr!("taskDetail.details.actualComplexity"),
            number(its.actual_complexity),
        ),
        (
            tr!("taskDetail.details.created"),
            when(Some(its.created_at.timestamp_millis())),
        ),
        (
            tr!("taskDetail.details.updated"),
            when(its.updated_at.map(|at| at.timestamp_millis())),
        ),
        (
            tr!("taskDetail.details.started"),
            when(its.started_at.map(|at| at.timestamp_millis())),
        ),
        (
            tr!("taskDetail.details.completed"),
            when(its.completed_at.map(|at| at.timestamp_millis())),
        ),
        (tr!("taskDetail.details.id"), Some(id.into_any())),
    ];
    let known = all.into_iter();
    known
        .filter_map(|(name, says)| Some((name, says?)))
        .collect()
}

/// A stale override is not a request to submit a global verdict.
fn valid_for_feedback(target: &TaskExecutionProject) -> bool {
    match target.effective_project_id {
        Some(id) => {
            target.project_id.is_none_or(|explicit| explicit == id)
                && target.projects.iter().any(|project| project.id == id)
        }
        None => target.project_id.is_none() && target.projects.is_empty(),
    }
}

/// Whether it delivered. It is for a person to say: that whoever did it calls it done teaches nothing.
#[component]
fn Verdict(id: Uuid) -> impl IntoView {
    let notices = use_notices();
    let (busy, said) = (RwSignal::new(false), RwSignal::new(false));
    let says = move |score: f64| {
        busy.set(true);
        leptos::task::spawn_local(async move {
            let path = format!("{}/execution-project", at(id));
            let target = match api::get::<TaskExecutionProject>(&path).await {
                Ok(target) if valid_for_feedback(&target) => target,
                _ => {
                    busy.try_set(false);
                    notices.failed(tr!("tasks.verdict.failed"));
                    return;
                }
            };
            let opinion = CreateFeedbackRequest {
                target_type: FeedbackTarget::Task,
                target_id: id,
                score,
                comment: None,
                project_id: target.effective_project_id,
                session_id: None,
            };
            match api::change(Method::POST, "/api/feedback", Some(&opinion)).await {
                Ok(()) => {
                    said.try_set(true);
                }
                Err(why) => {
                    leptos::logging::warn!("{}", why.said());
                    notices.failed(tr!("tasks.verdict.failed"));
                }
            }
            busy.try_set(false);
        });
    };
    let button = move |drawing, word: String, score: f64| {
        view! {
            <button type="button" class="vw-bouton vw-bouton--petit" disabled=busy on:click=move |_| says(score)>
                {icon(drawing)}{word}
            </button>
        }
    };
    view! {
        <div class="po-card po-verdict" role="group" aria-label=tr!("tasks.verdict.prompt")>
            {move || if said.get() {
                view! { <p role="status">{tr!("tasks.verdict.recorded")}</p> }.into_any()
            } else {
                view! {
                    <p>{tr!("tasks.verdict.prompt")}</p>
                    {button(lu::LuThumbsUp, tr!("tasks.verdict.delivered"), 1.0)}
                    {button(lu::LuThumbsDown, tr!("tasks.verdict.missed"), -1.0)}
                }
                .into_any()
            }}
        </div>
    }
}

// ============================================================================
// Its steps
// ============================================================================

#[component]
fn Steps(
    steps: Memo<Vec<StepSeen>>,
    task: Reading<TaskWhole>,
    doing: RwSignal<Option<Doing>>,
) -> impl IntoView {
    let notices = use_notices();
    let done = move || {
        let steps = steps.read();
        steps.iter().filter(|step| step.status.is_over()).count()
    };
    let total = move || steps.read().len();
    let says = move || match total() {
        0 => String::new(),
        total => tr!("taskDetail.steps.completed", done = done(), total = total),
    };
    let filled = move || format!("width:{}%", done() * 100 / total().max(1));
    let row = move |(n, step): (usize, StepSeen)| {
        let id = step.id;
        let at = format!("/api/steps/{id}");
        let choose = {
            let at = at.clone();
            Callback::new(move |status: StepStatus| {
                let at = at.clone();
                let changed = UpdateStepRequest {
                    status: Some(status.clone()),
                    ..Default::default()
                };
                leptos::task::spawn_local(async move {
                    match api::change(Method::PATCH, &at, Some(&changed)).await {
                        Ok(()) => notices.done(tr!("taskDetail.toast.stepStatusUpdated")),
                        Err(why) => notices.failed(why.said()),
                    }
                    task.again();
                });
                task.amend(|it| {
                    if let Some(step) = it.steps.iter_mut().find(|step| step.id == id) {
                        step.status = status;
                    }
                });
            })
        };
        let delete = move || {
            let at = at.clone();
            leptos::task::spawn_local(async move {
                match api::change(Method::DELETE, &at, None::<&()>).await {
                    Ok(()) => {
                        task.amend(|it| it.steps.retain(|step| step.id != id));
                        notices.done(tr!("taskDetail.toast.stepDeleted"));
                    }
                    Err(why) => notices.failed(why.said()),
                }
            });
        };
        let edited = step.clone();
        let actions = vec![
            Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
                doing.set(Some(Doing::TheStep(edited.clone())))
            }),
            Action::new(tr!("tasks.actions.delete"), lu::LuTrash2, delete).once_sure(
                tr!("tasks.rows.deleteStepTitle"),
                tr!("tasks.rows.deleteStepBody"),
            ),
        ];
        let checks = step.verification.filter(|it| !it.trim().is_empty());
        let checks = checks.map(|text| tr!("tasks.rows.verify", text = text));
        let (status, ended, menu_of) = (step.status, step.completed_at, step.description.clone());
        let over = status.is_over();
        view! {
            <Row title=step.description says=checks.unwrap_or_default() over=Signal::stored(over)
                leading=ViewFnOnce::from(move || view! { <span class="po-number">{n + 1}</span> })
                trailing=ViewFnOnce::from(move || ended.map(|at| view! {
                    <RelativeTime ms=at.timestamp_millis() before=tr!("tasks.rows.donePrefix") />
                }))
                facts=ViewFnOnce::from(move || view! { <StatusChoice status=Signal::stored(status) on_choice=choose /> })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
        }
    };
    let numbered = move || steps.get().into_iter().enumerate().collect::<Vec<_>>();
    let as_is =
        |(n, step): &(usize, StepSeen)| (*n, serde_json::to_string(step).unwrap_or_default());
    view! {
        <Section title=tr!("taskDetail.steps.title") count=Signal::derive(move || Some(total()))
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("taskDetail.steps.add") on_press=move || doing.set(Some(Doing::AStep)) />
            })>
            <Show when=move || { total() > 0 } fallback=|| view! { <Nothing says=tr!("taskDetail.steps.none") /> }>
                <p class="po-list-head"><span>{says}</span></p>
                <div class="po-level po-level--wide po-tone--success" aria-hidden="true"><span style=filled></span></div>
                <Rows label=tr!("taskDetail.steps.title")><For each=numbered key=as_is children=row /></Rows>
            </Show>
        </Section>
    }
}

/// A step to write, or to write again.
#[component]
fn WriteStep(
    task: Uuid,
    #[prop(optional)] step: Option<StepSeen>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let was = step.as_ref().map(|it| it.id);
    let checks = step.as_ref().and_then(|it| it.verification.clone());
    let checks = RwSignal::new(checks.unwrap_or_default());
    let description = RwSignal::new(step.map(|it| it.description).unwrap_or_default());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(says) = filled(description) else {
            return wrong.set(Some(tr!("forms.error.description")));
        };
        let done = move || {
            on_done.try_run(());
            notices.done(match was {
                Some(_) => tr!("taskDetail.toast.stepUpdated"),
                None => tr!("taskDetail.toast.stepAdded"),
            });
        };
        match was {
            Some(id) => {
                let changed = UpdateStepRequest {
                    description: Some(says),
                    verification: Some(checks.read_untracked().trim().to_string()),
                    status: None,
                };
                let at = format!("/api/steps/{id}");
                sends(changed, Method::PATCH, at, open, busy, wrong, done);
            }
            None => {
                let new = AddStepRequest {
                    description: says,
                    verification: filled(checks),
                };
                let at = format!("{}/steps", at(task));
                sends(new, Method::POST, at, open, busy, wrong, done);
            }
        }
    };
    let title = match was {
        Some(_) => tr!("taskDetail.dialog.editStep"),
        None => tr!("taskDetail.dialog.addStep"),
    };
    view! {
        <Form title=title save=tr!("siteKnowledge.note.save") open=open busy=busy on_save=save>
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.stepDescription") value=description
                error=wrong autofocus=true />
            <Field label=tr!("forms.field.verification") hint=tr!("forms.placeholder.stepVerification") value=checks />
        </Form>
    }
}

// ============================================================================
// What it waits for, and what waits for it
// ============================================================================

#[component]
fn Others(
    of: Reading<Vec<TaskSeen>>,
    #[prop(into)] title: String,
    #[prop(into)] nothing: String,
    /// The task that waits for them: it can stop.
    #[prop(optional)]
    waits: Option<Uuid>,
    #[prop(optional, into)] action: ViewFnOnce,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let row = move |other: TaskSeen| {
        let title = title_of(&other);
        let unlink = waits.map(|task| {
            let at = format!("{}/dependencies/{}", at(task), other.id);
            let run = move || {
                let at = at.clone();
                leptos::task::spawn_local(async move {
                    match api::change(Method::DELETE, &at, None::<&()>).await {
                        Ok(()) => {
                            of.again();
                            notices.done(tr!("taskDetail.toast.dependencyRemoved"));
                        }
                        Err(why) => notices.failed(why.said()),
                    }
                });
            };
            Action::new(tr!("taskDetail.dependencies.unlink"), lu::LuUnlink, run).once_sure(
                tr!("taskDetail.dependencies.unlinkTitle"),
                tr!("taskDetail.dependencies.unlinkBody", title = title),
            )
        });
        let menu_of = title.clone();
        view! {
            <Row title=title href=here.one(Concept::Tasks, other.id) over=Signal::stored(other.status == TaskStatus::Completed)
                facts=ViewFnOnce::from(move || view! { {shown(&other.status)}<Priority of=other.priority /> })
                menu=ViewFnOnce::from(move || unlink.map(|unlink| view! { <RowMenu of=menu_of actions=vec![unlink] /> })) />
        }
    };
    let label = title.clone();
    let list = move || match of.get() {
        Answer::Waiting => view! { <RowsToCome rows=1 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| of.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Answer::Ready(all) if all.is_empty() => {
            view! { <Nothing says=nothing.clone() /> }.into_any()
        }
        Answer::Ready(all) => {
            view! { <Rows label=label.clone()>{all.into_iter().map(row).collect_view()}</Rows> }
                .into_any()
        }
    };
    view! {
        <Section title=title count=Signal::derive(move || of.ready().map(|all| all.len())) action=action>{list}</Section>
    }
}

/// Another task of the plan, that this one will wait for.
#[component]
fn WaitFor(
    task: Uuid,
    plan: Option<Uuid>,
    /// Those that cannot be chosen.
    known: Vec<Uuid>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let others = reading(move || {
        let plan = plan.map(|it| it.to_string());
        async move {
            let mut all = Vec::<TaskListed>::new();
            loop {
                let after = all.len().to_string();
                let of = ("plan_id", plan.as_deref());
                let query = [of, ("offset", Some(&*after)), ("limit", Some("100"))];
                let page: PageOf<TaskListed> = api::get(&with_query("/api/tasks", &query)).await?;
                let is_last = page.items.is_empty() || all.len() + page.items.len() >= page.total;
                all.extend(page.items);
                if is_last {
                    return Ok(all);
                }
            }
        }
    });
    let chosen = RwSignal::new(String::new());
    let choices = Signal::derive(move || {
        let all = others.ready().unwrap_or_default().into_iter();
        let others = all.filter(|it| it.task.id != task && !known.contains(&it.task.id));
        let named = |it: TaskListed| {
            let says = format!("{} — {}", title_of(&it.task), it.task.status.word());
            Choice::new(it.task.id.to_string(), says)
        };
        with_all("–".to_string(), others.map(named))
    });
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Ok(other) = chosen.read_untracked().parse::<Uuid>() else {
            return wrong.set(Some(tr!("forms.error.required")));
        };
        let with = AddDependenciesRequest {
            depends_on: vec![other],
        };
        let at = format!("{}/dependencies", at(task));
        sends(with, Method::POST, at, open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("taskDetail.toast.dependencyAdded"));
        });
    };
    view! {
        <Form title=tr!("taskDetail.dialog.addDependency") save=tr!("taskDetail.dialog.add") open=open busy=busy on_save=save>
            <Select label=tr!("nomenclature.tasks.singular") choices=choices value=chosen titled=true />
            {move || {
                let unread = match others.get() {
                    Answer::Failed(why) => Some(why.said()),
                    _ => None,
                };
                wrong.get().or(unread).map(|says| view! { <p class="vw-champ-erreur" role="alert">{says}</p> })
            }}
        </Form>
    }
}

// ============================================================================
// What was decided, and what came of it
// ============================================================================

#[component]
fn Decisions(decisions: Memo<Vec<DecisionNode>>, on_add: Callback<()>) -> impl IntoView {
    let here = Here::using();
    let row = move |it: DecisionNode| {
        let title = super::decisions::title_of(&it);
        let chosen = it.chosen_option.filter(|it| !it.is_empty());
        let when = it.decided_at.timestamp_millis();
        view! {
            <Row title=title href=here.one(Concept::Decisions, it.id) says=words::gist(&it.rationale)
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
                facts=ViewFnOnce::from(move || view! {
                    {shown(&it.status)}
                    {chosen.map(|chosen| view! {
                        <Fact drawing=lu::LuCircleCheck title=tr!("tasks.rows.chosen", option = chosen) says=chosen.clone() />
                    })}
                }) />
        }
    };
    view! {
        <Section title=tr!("taskDetail.decisions.title") count=Signal::derive(move || Some(decisions.read().len()))
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("taskDetail.decisions.add") on_press=move || on_add.run(()) />
            })>
            <Show when=move || !decisions.read().is_empty() fallback=|| view! { <Nothing says=tr!("taskDetail.decisions.none") /> }>
                <Rows label=tr!("taskDetail.decisions.title")>{move || decisions.get().into_iter().map(row).collect_view()}</Rows>
            </Show>
        </Section>
    }
}

#[component]
fn WriteDecision(task: Uuid, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let new = || RwSignal::new(String::new());
    let (description, rationale, aside, chosen) = (new(), new(), new(), new());
    let (wrong, unsaid, busy) = (
        RwSignal::new(None),
        RwSignal::new(None),
        RwSignal::new(false),
    );
    let save = move || {
        let (said, why) = (filled(description), filled(rationale));
        if said.is_none() {
            wrong.set(Some(tr!("forms.error.description")));
        }
        if why.is_none() {
            unsaid.set(Some(tr!("forms.error.rationale")));
        }
        let Some((description, rationale)) = said.zip(why) else {
            return;
        };
        let aside = aside.read_untracked();
        let aside = aside.split(',').map(|it| it.trim().to_string());
        let with = CreateDecisionRequest {
            description,
            rationale,
            alternatives: Some(aside.filter(|it| !it.is_empty()).collect()),
            chosen_option: filled(chosen),
            run_id: None,
        };
        let at = format!("{}/decisions", at(task));
        sends(with, Method::POST, at, open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("taskDetail.toast.decisionAdded"));
        });
    };
    view! {
        <Form title=tr!("taskDetail.dialog.addDecision") save=tr!("ui.create") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.description") hint=tr!("forms.placeholder.decision") value=description error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.rationale") hint=tr!("forms.placeholder.rationale") value=rationale error=unsaid />
            <Field label=tr!("forms.field.alternatives") hint=tr!("forms.placeholder.alternatives") value=aside />
            <Field label=tr!("forms.field.chosenOption") hint=tr!("forms.placeholder.chosenOption") value=chosen />
        </Form>
    }
}

/// The conversations that worked on it.
#[component]
fn Talks(id: Uuid) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let talks = reading(move || {
        live.follow(EntityType::ChatSession);
        async move { api::get::<Vec<WorkedOn>>(&format!("{}/sessions", at(id))).await }
    });
    let row = move |WorkedOn { session, .. }: WorkedOn| {
        let title = session.title.filter(|it| !it.trim().is_empty());
        let title = title.unwrap_or_else(|| tr!("anchors.linked.untitled"));
        let works = session.activity.is_some_and(|it| it.streaming);
        let when = session.updated_at.timestamp_millis();
        view! {
            <Row title=title href=here.leads_to("chat_session", &session.id.to_string())
                leading=ViewFnOnce::from(|| icon(lu::LuMessageSquare))
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
                facts=ViewFnOnce::from(move || works.then(|| view! {
                    <span class=format!("po-status {}", Tone::Progress.class())>
                        {icon(Tone::Progress.icon())}{tr!("anchors.linked.active")}
                    </span>
                })) />
        }
    };
    let all = move || talks.ready().unwrap_or_default();
    view! {
        <Show when=move || !all().is_empty()>
            <Section title=tr!("taskDetail.discussions") count=Signal::derive(move || Some(all().len()))>
                <Rows label=tr!("taskDetail.discussions")>{move || all().into_iter().map(row).collect_view()}</Rows>
            </Section>
        </Show>
    }
}

/// Which model does it, among the names that the settings give. Nothing where there is none to choose.
#[component]
fn Model(id: Uuid, its: Memo<Option<TaskSeen>>) -> impl IntoView {
    let notices = use_notices();
    let known = reading(|| async { api::get::<Vec<ModelAlias>>("/api/chat/model-aliases").await });
    let mine = Memo::new(move |_| {
        let its = its.read();
        its.as_ref().and_then(|it| it.model_alias.clone())
    });
    let names = Memo::new(move |_| {
        let known = known.ready().unwrap_or_default().into_iter();
        // One that the settings do not have any more is still that of the task.
        let mut names: Vec<String> = known.map(|it| it.alias).chain(mine.get()).collect();
        names.sort();
        names.dedup();
        names
    });
    let choices = Signal::derive(move || {
        let names = names.get().into_iter();
        with_all(
            tr!("providers.run.modelAliasInherit"),
            names.map(|name| Choice::new(name.clone(), name)),
        )
    });
    let chosen = RwSignal::new(String::new());
    Effect::new(move |_| chosen.set(mine.get().unwrap_or_default()));
    Effect::new(move |before: Option<String>| {
        let now = chosen.get();
        let was = mine.get_untracked().unwrap_or_default();
        if before.is_some() && now != was {
            let changed = UpdateTaskRequest {
                model_alias: Some(now.clone()),
                ..Default::default()
            };
            let done = tr!("taskDetail.toast.aliasUpdated");
            change(notices, id, changed, done, move || {
                chosen.try_set(was);
            });
        }
        now
    });
    view! {
        <Show when=move || !names.read().is_empty()>
            <div class="po-form po-model">
                <Select label=tr!("providers.run.modelAlias") choices=choices value=chosen titled=true />
            </div>
        </Show>
    }
}

/// Explicit task project choice. Re-read the same contract after a write.
#[component]
fn ExecutionProject(id: Uuid, status: Signal<TaskStatus>, on_done: Callback<()>) -> impl IntoView {
    let (live, notices) = (live::using(), use_notices());
    let state = reading(move || {
        live.follow(EntityType::Task);
        live.follow(EntityType::Plan);
        async move { api::get::<TaskExecutionProject>(&format!("{}/execution-project", at(id))).await }
    });
    let chosen = RwSignal::new(String::new());
    let busy = RwSignal::new(false);
    Effect::new(move |_| {
        if let Some(value) = state.ready() {
            chosen.set(
                value
                    .project_id
                    .map(|id| id.to_string())
                    .unwrap_or_default(),
            );
        }
    });
    let choices = Signal::derive(move || {
        let value = state.ready();
        let mut options = Vec::new();
        if let Some(value) = value {
            if let Some(old) = value
                .project_id
                .filter(|id| !value.projects.iter().any(|p| p.id == *id))
            {
                options.push(Choice::new(
                    old.to_string(),
                    tr!("forms.invalidExecutionProject"),
                ));
            }
            options.extend(
                value
                    .projects
                    .into_iter()
                    .map(|p| Choice::new(p.id.to_string(), p.name)),
            );
        }
        with_all(tr!("forms.inheritExecutionProject"), options)
    });
    let save = move |_| {
        if busy.get_untracked() || status.get_untracked() == TaskStatus::InProgress {
            return;
        }
        let Some(value) = state.ready() else {
            return;
        };
        let selected = chosen.get_untracked();
        if value
            .project_id
            .map(|id| id.to_string())
            .unwrap_or_default()
            == selected
        {
            return;
        }
        let path = format!("{}/execution-project", at(id));
        busy.set(true);
        leptos::task::spawn_local(async move {
            let result = if selected.is_empty() {
                api::change(Method::DELETE, &path, None::<&()>).await
            } else if let Ok(project_id) = selected.parse::<Uuid>() {
                api::change(
                    Method::PUT,
                    &path,
                    Some(&SetTaskExecutionProjectRequest { project_id }),
                )
                .await
            } else {
                busy.set(false);
                return;
            };
            match result {
                Ok(()) => {
                    let expected = selected.parse::<Uuid>().ok();
                    match api::get::<TaskExecutionProject>(&path).await {
                        Ok(current) if current.project_id == expected => on_done.run(()),
                        Ok(_) => notices.failed(tr!("forms.executionProjectNotSaved")),
                        Err(why) => notices.failed(why.said()),
                    }
                    state.again();
                }
                Err(why) => notices.failed(why.said()),
            }
            busy.set(false);
        });
    };
    view! {
        <div class="po-form po-model">
            <Show when=move || state.ready().is_some()>
                <Select label=tr!("forms.executionProject") choices=choices value=chosen titled=true />
                <p>{move || state.ready().and_then(|it| it.projects.into_iter().find(|p| Some(p.id) == it.effective_project_id)).map(|p| p.name).unwrap_or_else(|| tr!("forms.invalidExecutionProject"))}</p>
                <button type="button" class="vw-bouton" on:click=save
                    disabled=move || busy.get() || status.get() == TaskStatus::InProgress || state.ready().is_none_or(|it| it.project_id.map(|id| id.to_string()).unwrap_or_default() == chosen.get())>
                    {tr!("forms.saveExecutionProject")}
                </button>
            </Show>
            {move || match state.get() {
                Answer::Failed(why) => Some(view! { <p class="vw-champ-erreur" role="alert">{why.said()}</p> }),
                _ => None,
            }}
        </div>
    }
}

#[cfg(test)]
mod feedback_scope {
    use super::*;
    use po_contract::plans::PlanProject;

    #[test]
    fn only_a_member_or_a_truly_global_task_can_receive_feedback() {
        let id = Uuid::from_u128(1);
        let mut target = TaskExecutionProject {
            project_id: None,
            effective_project_id: None,
            projects: vec![],
        };
        assert!(valid_for_feedback(&target));
        target.project_id = Some(id);
        assert!(!valid_for_feedback(&target));
        target.effective_project_id = Some(id);
        assert!(!valid_for_feedback(&target));
        target.projects.push(PlanProject {
            id,
            name: "This".into(),
            slug: "this".into(),
        });
        assert!(valid_for_feedback(&target));
        target.project_id = Some(Uuid::from_u128(2));
        assert!(!valid_for_feedback(&target));
        target.project_id = None;
        assert!(valid_for_feedback(&target));
        target.effective_project_id = None;
        assert!(!valid_for_feedback(&target));
    }
}
