//! Only a confirmed form can request a run. Refreshing history, following
//! the runner link and replaying events must remain read-only.
mod review;

use super::*;
use crate::ui::{Field, Form};
use futures_util::{StreamExt, TryStreamExt, stream};
use po_contract::{plans::PlanProject, tasks::TaskExecutionProject};
use review::{Review, Started};
use uuid::Uuid;

async fn prepare(whole: &PlanWhole, workspace: &str) -> api::Asked<(Review, Vec<String>)> {
    let path = format!("/api/workspaces/{}/projects", encoded(workspace));
    let projects: Vec<ProjectSeen> = api::get(&path).await?;
    let members: Vec<PlanProject> =
        api::get(&format!("/api/plans/{}/project", whole.plan.id)).await?;
    let targets = stream::iter(whole.tasks.iter().map(|t| t.task.id))
        .map(|id| async move {
            let path = format!("/api/tasks/{id}/execution-project");
            api::get::<TaskExecutionProject>(&path)
                .await
                .map(|p| (id, p))
        })
        .buffered(6)
        .try_collect::<Vec<_>>()
        .await?;
    let review =
        review::review(whole, &projects, &members, &targets).ok_or(api::Failure::Inconsistent)?;
    let mut tasks = Vec::new();
    for (entry, target) in whole.tasks.iter().zip(&review.scope.tasks) {
        let project = projects
            .iter()
            .find(|p| p.id == target.project_id)
            .ok_or(api::Failure::Inconsistent)?;
        let name = super::super::tasks::title_of(&entry.task);
        let status = target.status.word();
        tasks.push(format!("{name} · {status} → {}", project.slug));
    }
    Ok((review, tasks))
}

// A missing readback cannot undo a successful POST. Show its ID instead of
// inviting a second start, and never retry an ambiguous write here.
enum Outcome {
    Recorded,
    Accepted(Uuid),
    Refused(String),
    Unconfirmed,
}

async fn start(review: Review, body: serde_json::Value) -> Outcome {
    let path = format!("/api/plans/{}/run", review.id);
    let started = match api::write::<Started>(Method::POST, &path, &body).await {
        Ok(started) if review.accepted(&started) => started,
        Err(
            why @ api::Failure::Refused {
                status: 400 | 401 | 403 | 404 | 409 | 422,
                ..
            },
        ) => return Outcome::Refused(why.said()),
        _ => return Outcome::Unconfirmed,
    };
    let saved = api::get::<op::Run>(&format!("/api/runs/{}", started.run_id)).await;
    if saved.is_ok_and(|run| review::recorded(&started, &body, &run)) {
        Outcome::Recorded
    } else {
        Outcome::Accepted(started.run_id)
    }
}

#[component]
pub(super) fn Start(
    whole: PlanWhole,
    sending: RwSignal<bool>,
    refresh: Callback<()>,
) -> impl IntoView {
    let here = Here::using();
    let route = super::super::one::named_here();
    let workspace = StoredValue::new(here.slug.get_untracked());
    let id = whole.plan.id;
    let current = move || {
        here.slug.get_untracked() == workspace.get_value()
            && route.get_untracked().parse::<Uuid>().ok() == Some(id)
    };
    let title = whole.plan.title.clone();
    let whole = StoredValue::new(whole);
    let notices = use_notices();
    let preparing = RwSignal::new(false);
    let open = RwSignal::new(false);
    let ready = StoredValue::new(None::<Review>);
    let rows = RwSignal::new(Vec::<String>::new());
    let usd = RwSignal::new(String::new());
    let tokens = RwSignal::new(String::new());
    let invalid = RwSignal::new(false);
    let show = move |_| {
        if preparing.get_untracked() || sending.get_untracked() || !current() {
            return;
        }
        preparing.set(true);
        let plan = whole.get_value();
        let slug = workspace.get_value();
        leptos::task::spawn_local(async move {
            let prepared = prepare(&plan, &slug).await;
            if preparing.is_disposed() {
                return;
            }
            preparing.set(false);
            if !current() {
                return;
            }
            match prepared {
                Ok((review, tasks)) => {
                    let mut lines = vec![format!("{} · {}", review.slug, review.root)];
                    lines.extend(tasks);
                    ready.set_value(Some(review));
                    rows.set(lines);
                    usd.set(String::new());
                    tokens.set(String::new());
                    invalid.set(false);
                    open.set(true);
                }
                Err(_) => notices.failed(tr!("front.runForm.changed")),
            }
        });
    };
    let confirm = move || {
        if !open.get_untracked() || sending.get_untracked() || !current() {
            return;
        }
        let Some(review) = ready.get_value() else {
            return;
        };
        let Some(body) = review.request(&usd.get_untracked(), &tokens.get_untracked()) else {
            invalid.set(true);
            return;
        };
        sending.set(true);
        open.set(false);
        ready.set_value(None);
        leptos::task::spawn_local(async move {
            let result = start(review, body).await;
            if sending.is_disposed() {
                return;
            }
            sending.set(false);
            match result {
                Outcome::Recorded => (),
                Outcome::Accepted(id) => {
                    notices.done(tr!("front.runForm.accepted", id = id.to_string()))
                }
                Outcome::Refused(why) => notices.failed(why),
                Outcome::Unconfirmed => notices.failed(tr!("front.runForm.unconfirmed")),
            }
            refresh.try_run(());
        });
    };
    view! {
        <button type="button" class="vw-bouton" data-plan-start=""
            disabled=move ||preparing.get() || sending.get() on:click=show>{tr!("planDetail.header.run")}</button>
        <Show when=move ||open.get()>
            <Form title=title.clone() save=tr!("planDetail.header.run") open=open busy=sending on_save=confirm>
                <p>{tr!("front.runForm.review")}</p>
                <ul>{move ||rows.get().into_iter().map(|line|view!{<li><bdi>{line}</bdi></li>}).collect_view()}</ul>
                <div data-run-usd=""><Field label=tr!("front.catalogPolicy.runUsd") value=usd autofocus=true /></div>
                <div data-run-tokens=""><Field label=tr!("front.runForm.tokens") value=tokens /></div>
                {move ||invalid.get().then(||view!{<p class="vw-champ-erreur" role="alert">{tr!("front.runForm.invalid")}</p>})}
            </Form>
        </Show>
    }
}
