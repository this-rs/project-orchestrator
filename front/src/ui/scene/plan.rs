//! A plan as it goes: its tasks are built at the pace of the work itself. All of it comes from the server.

use std::cell::RefCell;
use std::rc::Rc;

use leptos::prelude::*;
use po_contract::events::EntityType;
use po_contract::plans::PlanWhole;
use po_contract::tasks::{TaskStatus, TaskWhole};
use po_scene::live::{Live as Going, Stage as How, Task};
use po_scene::{Look, Picture};

use super::stage::{Clock, Drawn, Hand, Mark, numbers};
use super::{Board, Named};
use crate::api::{self, encoded};
use crate::nav;
use crate::reading::{Answer, reading};
use crate::shell::Here;
use crate::{live, tr};

impl Drawn for Going {
    fn at(&self, look: &Look) -> Picture {
        Going::at(self, look)
    }

    fn marks(&self, look: &Look, _wide: f64) -> Vec<Mark> {
        numbers(self.feet(look))
    }
}

fn how(status: &TaskStatus) -> How {
    match status {
        TaskStatus::InProgress => How::UnderWay,
        TaskStatus::Completed => How::Done,
        TaskStatus::Failed => How::Failed,
        // What was interrupted waits for somebody to go on with it.
        TaskStatus::Pending | TaskStatus::Blocked | TaskStatus::Interrupted => How::Planned,
    }
}

fn said(status: &TaskStatus) -> String {
    match status {
        TaskStatus::Pending => tr!("chatA-tools.viz.iso.live.status.pending"),
        TaskStatus::Blocked => tr!("chatA-tools.viz.iso.live.status.blocked"),
        TaskStatus::InProgress => tr!("chatA-tools.viz.iso.live.status.in_progress"),
        TaskStatus::Completed => tr!("chatA-tools.viz.iso.live.status.completed"),
        TaskStatus::Failed => tr!("chatA-tools.viz.iso.live.status.failed"),
        TaskStatus::Interrupted => tr!("chatA-tools.viz.iso.live.status.interrupted"),
    }
}

fn named(it: &TaskWhole) -> String {
    let title = it
        .task
        .title
        .as_deref()
        .map(str::trim)
        .filter(|it| !it.is_empty());
    let first = || {
        it.task
            .description
            .lines()
            .next()
            .unwrap_or_default()
            .trim()
    };
    let name = title.unwrap_or_else(first);
    name.chars().take(60).collect()
}

fn task(it: &TaskWhole) -> Task {
    Task {
        id: it.task.id.to_string(),
        title: named(it),
        tags: it.task.tags.clone(),
        stage: how(&it.task.status),
        after: it.depends_on.iter().map(ToString::to_string).collect(),
        done_at: it.task.completed_at.map(|it| it.timestamp()),
    }
}

/// `id`: the plan.
#[component]
pub fn Plan(id: String) -> impl IntoView {
    let (live, here) = (live::using(), use_context::<Here>());
    let plan = {
        let id = id.clone();
        reading(move || {
            live.follow(EntityType::Plan);
            live.follow(EntityType::Task);
            let at = format!("/api/plans/{}", encoded(&id));
            async move { api::get::<PlanWhole>(&at).await }
        })
    };
    let scene = Rc::new(RefCell::new(Going::default()));
    let kept = StoredValue::new_local(scene);
    let (changed, clock, hand) = (Trigger::new(), Clock::new(), Hand::new());
    let shown = RwSignal::new((Vec::<Named>::new(), 0));
    Effect::new(move |_| {
        let Some(whole) = plan.ready() else {
            return;
        };
        let tasks: Vec<Task> = whole.tasks.iter().map(task).collect();
        let slug = here.map(|it| it.slug.get()).unwrap_or_default();
        kept.with_value(|scene| {
            let mut scene = scene.borrow_mut();
            scene.tell(&tasks, clock.now());
            let of = |id: &str| whole.tasks.iter().find(|it| it.task.id.to_string() == id);
            let one = |it: &TaskWhole| Named {
                label: named(it),
                color: how(&it.task.status).color(),
                says: Some(said(&it.task.status)),
                to: nav::of_entity(&slug, "task", &it.task.id.to_string()),
            };
            let all = scene.ids().filter_map(of).map(one).collect();
            shown.set((all, scene.hidden()));
        });
        changed.notify();
    });
    // What is brought to a task is seen leaving it.
    Effect::new(move |_| {
        if let Some(task) = live.brought.get() {
            kept.with_value(|scene| scene.borrow_mut().spark(&task, clock.now()));
            changed.notify();
        }
    });
    let is_empty = Memo::new(move |_| plan.ready().is_some_and(|it| it.tasks.is_empty()));
    let title = Memo::new(move |_| plan.ready().map(|it| it.plan.title).unwrap_or_default());
    let label = Signal::derive(move || tr!("chatA-tools.viz.iso.live.label", title = title.get()));
    let about = StoredValue::new(id);
    move || {
        let id = about.get_value();
        if title.read().is_empty() {
            return match plan.get() {
                Answer::Failed(why) if why.is_not_found() => {
                    view! { <p class="po-scene-says">{tr!("chatA-tools.viz.iso.live.unknownPlan", id = id)}</p> }.into_any()
                }
                Answer::Failed(why) => {
                    let says = tr!("chatA-tools.viz.iso.live.unreadable", id = id, detail = why.said());
                    view! { <p class="po-scene-says">{says}</p> }.into_any()
                }
                _ => view! { <p class="po-scene-says" role="status">{tr!("chatA-tools.viz.iso.live.loading")}</p> }.into_any(),
            };
        }
        if is_empty.get() {
            return view! { <p class="po-scene-says">{tr!("chatA-tools.viz.iso.live.empty")}</p> }
                .into_any();
        }
        let scene = kept.get_value();
        view! { <Board scene=scene changed=changed title=label label=label hand=hand clock=clock is_live=true
            named=Signal::derive(move || shown.get().0) hidden=Signal::derive(move || shown.get().1) /> }
        .into_any()
    }
}
