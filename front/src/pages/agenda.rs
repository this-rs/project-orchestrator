//! The day belongs to the account, not to one workspace. Intersect the
//! ordered IDs with the current workspace and only write individual links.
//! Replacing the list with this projection would lose the user's other tasks.
use gloo_net::http::Method;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::{events::EntityType, operations::Day, tasks::TaskListed};
use std::collections::HashMap;
use uuid::Uuid;

use super::operations::{rows, show};
use super::tasks::title_of;
use crate::api;
use crate::live;
use crate::moment::Moment;
use crate::nav::Concept;
use crate::reading::{Reading, reading};
use crate::shell::{Here, all_of};
use crate::tr;
use crate::ui::{Page, Row, Section, Status, use_notices};

type Work = (Day, Vec<TaskListed>);

fn change(work: Reading<Work>, day: &str, id: Uuid, remove: bool) -> impl IntoView + use<> {
    let path = format!("/api/day-plan/tasks/{id}?date={day}");
    let busy = RwSignal::new(false);
    let notices = use_notices();
    let label = if remove {
        tr!("taskDetail.dependencies.unlink")
    } else {
        tr!("taskDetail.dialog.add")
    };
    let clicked = move |_| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        let at = path.clone();
        let method = if remove { Method::DELETE } else { Method::POST };
        leptos::task::spawn_local(async move {
            let result = api::change(method, &at, None::<&()>).await;
            if busy.is_disposed() {
                return;
            }
            busy.set(false);
            if let Err(why) = result {
                notices.failed(why.said());
            }
            work.again();
        });
    };
    view! { <button class="vw-bouton" type="button" disabled=busy on:click=clicked>{label}</button> }
}

fn schedule(date: String) -> AnyView {
    let here = Here::using();
    let live = live::using();
    let read = reading(move || {
        live.follow(EntityType::DayPlan);
        live.follow(EntityType::Task);
        live.follow(EntityType::Plan);
        let slug = here.slug.get();
        let day = date.clone();
        async move {
            let tasks =
                all_of::<TaskListed>("/api/tasks", &[("workspace_slug", Some(&slug))]).await?;
            let at = format!("/api/day-plan?date={}", api::encoded(&day));
            let today = api::get::<Day>(&at).await?;
            if today.date != day {
                return Err(api::Failure::Inconsistent);
            }
            Ok((today, tasks))
        }
    });
    let body = show(read, move |(day, tasks)| {
        let order: HashMap<_, _> = day.tasks.into_iter().map(|t| (t.id, t.order)).collect();
        let (mut current, available): (Vec<_>, Vec<_>) = tasks
            .into_iter()
            .partition(|t| order.contains_key(&t.task.id));
        current.sort_by_key(|t| (order[&t.task.id], t.task.id));
        let list = |items: Vec<TaskListed>, planned: bool| {
            let date = day.date.clone();
            rows(items, move |t| {
                let id = t.task.id;
                let info = format!("{} · {}", t.plan_title, t.task.status.word());
                let action = change(read, &date, id, planned);
                view! { <Row title=title_of(&t.task) href=here.one(Concept::Tasks,id) says=info
                menu=ViewFnOnce::from(move ||action) /> }
            })
        };
        let assigned = list(current, true);
        let rest = list(available, false);
        view! {
            <Section title=day.date>{assigned}</Section>
            <Section title=Concept::Tasks.name()>{rest}</Section>
        }
        .into_any()
    });
    body.into_any()
}

#[component]
pub fn Today() -> impl IntoView {
    let now = Moment::now();
    let local = format!("{:04}-{:02}-{:02}", now.year, now.month.0, now.day);
    let date = use_query_map()
        .get_untracked()
        .get("date")
        .filter(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").is_ok())
        .unwrap_or(local);
    let day = RwSignal::new(date);
    crate::address::keep([("date", day)]);
    view! {
        <Page title=tr!("nomenclature.today.plural")>
            <input type="date" aria-label=tr!("nomenclature.today.plural") prop:value=move ||day.get()
                on:change=move |e|{let v=event_target_value(&e);if !v.is_empty(){day.set(v);}} />
            <For each=move || [day.get()] key=String::clone let(date)>{schedule(date)}</For>
        </Page>
    }
}
