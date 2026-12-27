//! An upkeep request waits for the server's report. A successful response may
//! still contain failed bootstrap steps or warnings from skill maintenance.
use gloo_net::http::Method;
use leptos::prelude::*;
use serde::Deserialize;
use serde_json::json;
use uuid::Uuid;

use super::super::settings::administrator;
use crate::api;
use crate::shell::Here;
use crate::tr;
use crate::ui::{Choice, Select, Sheet};

#[derive(Deserialize)]
struct Scores {
    fabric_scores_computed: bool,
    nodes_updated: usize,
    risk_scores_computed: usize,
}

#[derive(Deserialize)]
struct Bootstrap {
    steps_completed: Vec<Step>,
    steps_failed: Vec<Failed>,
}

#[derive(Deserialize)]
struct Step {
    step: String,
}

#[derive(Deserialize)]
struct Failed {
    step: String,
    error: String,
}

#[derive(Deserialize)]
struct Skills {
    level: String,
    warnings: Vec<String>,
    tracking: Tracking,
}

#[derive(Deserialize)]
struct Tracking {
    maintenance_level: String,
    success_rate: f64,
    before: Snapshot,
    after: Snapshot,
}

#[derive(Deserialize)]
struct Snapshot {
    skill_count: i64,
    note_count: i64,
    active_synapses: i64,
}

#[derive(Clone)]
struct Report {
    lines: Vec<String>,
    warnings: Vec<String>,
}

async fn run(project: Uuid, task: &str, level: &str) -> api::Asked<Report> {
    let target = json!({"project_id": project});
    match task {
        "scores" => {
            let result: Scores =
                api::write(Method::POST, "/api/admin/update-fabric-scores", &target).await?;
            if !result.fabric_scores_computed {
                return Err(api::Failure::Inconsistent);
            }
            Ok(Report {
                lines: vec![
                    format!("{} · {}", tr!("front.explore.nodes"), result.nodes_updated),
                    format!(
                        "{} · {}",
                        tr!("front.upkeep.risks"),
                        result.risk_scores_computed
                    ),
                ],
                warnings: Vec::new(),
            })
        }
        "bootstrap" => {
            let result: Bootstrap = api::write(
                Method::POST,
                "/api/admin/bootstrap-knowledge-fabric",
                &target,
            )
            .await?;
            if result.steps_completed.is_empty() && result.steps_failed.is_empty() {
                return Err(api::Failure::Inconsistent);
            }
            Ok(Report {
                lines: result
                    .steps_completed
                    .into_iter()
                    .map(|it| format!("{} · {}", tr!("ui.status.completed"), it.step))
                    .collect(),
                warnings: result
                    .steps_failed
                    .into_iter()
                    .map(|it| format!("{} · {} · {}", tr!("ui.status.failed"), it.step, it.error))
                    .collect(),
            })
        }
        "skills" if matches!(level, "hourly" | "daily" | "weekly" | "full") => {
            let result: Skills = api::write(
                Method::POST,
                "/api/admin/skill-maintenance",
                &json!({"project_id": project, "level": level}),
            )
            .await?;
            let report = result.tracking;
            if result.level != level
                || report.maintenance_level != level
                || !(0.0..=1.0).contains(&report.success_rate)
            {
                return Err(api::Failure::Inconsistent);
            }
            let (before, after) = (report.before, report.after);
            Ok(Report {
                lines: vec![
                    format!(
                        "{} · {:.0}%",
                        tr!("front.upkeep.success"),
                        report.success_rate * 100.0
                    ),
                    format!(
                        "{} · {} → {}",
                        tr!("nav.concepts.skills"),
                        before.skill_count,
                        after.skill_count
                    ),
                    format!(
                        "{} · {} → {}",
                        tr!("nav.concepts.notes"),
                        before.note_count,
                        after.note_count
                    ),
                    format!(
                        "{} · {} → {}",
                        tr!("intelDashboard.stats.synapses"),
                        before.active_synapses,
                        after.active_synapses
                    ),
                ],
                warnings: result.warnings,
            })
        }
        _ => Err(api::Failure::Inconsistent),
    }
}

#[component]
pub(super) fn Upkeep(project: Uuid) -> impl IntoView {
    let open = RwSignal::new(false);
    administrator().then(|| {
        view! {
            <button type="button" class="vw-bouton vw-bouton--petit" data-upkeep=project.to_string()
                on:click=move |_| open.set(true)>{tr!("front.upkeep.title")}</button>
            {move || open.get().then(|| view! { <Review project=project open=open /> })}
        }
    })
}

#[component]
fn Review(project: Uuid, open: RwSignal<bool>) -> impl IntoView {
    let here = Here::using();
    let task = RwSignal::new("scores".to_owned());
    let level = RwSignal::new("hourly".to_owned());
    let busy = RwSignal::new(false);
    let result = RwSignal::new(None::<Report>);
    let close = Callback::new(move |()| {
        if !busy.get_untracked() {
            open.set(false);
        }
    });
    let execute = move |_| {
        if busy.get_untracked() || result.read_untracked().is_some() || !administrator() {
            return;
        }
        let (task, level) = (task.get_untracked(), level.get_untracked());
        busy.set(true);
        leptos::task::spawn_local(async move {
            let report = run(project, &task, &level)
                .await
                .unwrap_or_else(|why| Report {
                    lines: Vec::new(),
                    warnings: vec![why.said()],
                });
            result.try_set(Some(report));
            busy.try_set(false);
        });
    };
    let tasks = vec![
        Choice::new("scores", tr!("front.upkeep.scores")),
        Choice::new("bootstrap", tr!("front.upkeep.bootstrap")),
        Choice::new("skills", tr!("front.upkeep.skills")),
    ];
    let levels = vec![
        Choice::new("hourly", tr!("front.upkeep.hourly")),
        Choice::new("daily", tr!("front.upkeep.daily")),
        Choice::new("weekly", tr!("front.upkeep.weekly")),
        Choice::new("full", tr!("front.upkeep.full")),
    ];
    view! {
        <Sheet title=tr!("front.upkeep.title") on_close=close actions=move || view! {
            <button type="button" class="vw-bouton" disabled=busy on:click=move |_| close.run(())>
                {move || if result.read().is_some() { tr!("ui.close") } else { tr!("ui.cancel") }}
            </button>
            <button type="button" class="vw-bouton vw-bouton--primaire" disabled=move || busy.get() || result.read().is_some()
                on:click=execute>{tr!("planDetail.header.run")}</button>
        }>
            <p>{tr!("forms.field.project")}" · "{move || here.project_named(&project.to_string()).unwrap_or_else(||project.to_string())}</p>
            <fieldset class="po-form" disabled=move || busy.get() || result.read().is_some()>
                <Select label=tr!("front.upkeep.task") choices=tasks value=task titled=true />
                <div hidden=move || task.get() != "skills">
                    <Select label=tr!("front.upkeep.level") choices=levels value=level titled=true />
                </div>
            </fieldset>
            <p class="po-hint">{move || match task.get().as_str() {
                "bootstrap" => tr!("front.upkeep.global"),
                "skills" if level.get() != "hourly" => tr!("front.upkeep.energy"),
                "skills" => tr!("front.upkeep.lifecycle"),
                _ => tr!("front.upkeep.recompute"),
            }}</p>
            {move || result.get().map(|report| view! {
                <div data-upkeep-report="" role="status">
                    {report.lines.into_iter().map(|text| view! { <p>{text}</p> }).collect_view()}
                </div>
                {report.warnings.into_iter().map(|text| view! { <p role="alert">{text}</p> }).collect_view()}
            })}
        </Sheet>
    }
}
