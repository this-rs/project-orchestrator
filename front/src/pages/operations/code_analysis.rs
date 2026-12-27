//! Code graph operations for a software project. A calculated implementation
//! is a preview until a durable plan and its tasks can be read back.
use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::plans::PlanWhole;
use serde::Deserialize;
use serde_json::json;
use uuid::Uuid;

use super::super::settings::administrator;
use crate::api;
use crate::nav::Concept;
use crate::shell::Here;
use crate::tr;
use crate::ui::{Choice, Select, Sheet, TextArea};

#[derive(Deserialize)]
struct Processes {
    processes: Vec<Process>,
}

#[derive(Deserialize)]
struct Process {
    label: String,
    steps: Vec<String>,
}

#[derive(Deserialize)]
struct Communities {
    communities: Vec<Community>,
}

#[derive(Deserialize)]
struct Community {
    label: String,
    members: Vec<String>,
    cohesion: f64,
    enriched_by: Option<String>,
}

#[derive(Deserialize)]
struct Implementation {
    summary: String,
    total_risk: String,
    plan_id: Option<Uuid>,
    phases: Vec<Phase>,
    #[serde(default)]
    test_files: Vec<String>,
}

#[derive(Deserialize)]
struct Phase {
    phase_number: usize,
    description: String,
    #[serde(default)]
    modifications: Vec<Change>,
    #[serde(default)]
    branches: Vec<Branch>,
}

#[derive(Deserialize)]
struct Change {
    file: String,
    reason: String,
}

#[derive(Deserialize)]
struct Branch {
    files: Vec<String>,
    reason: String,
}

#[derive(Clone, Default)]
struct Report {
    summary: String,
    sections: Vec<(String, Vec<String>)>,
    plan: Option<Uuid>,
    warning: Option<String>,
}

async fn calculate(
    slug: String,
    task: String,
    description: String,
    entries: String,
    scope: String,
    create: bool,
) -> api::Asked<Report> {
    let target = json!({"project_slug": slug});
    let mut report = Report::default();
    match task.as_str() {
        "processes" => {
            let found: Processes =
                api::write(Method::POST, "/api/code/processes/detect", &target).await?;
            report.sections = found
                .processes
                .into_iter()
                .map(|p| (p.label, p.steps))
                .collect();
        }
        "communities" => {
            let found: Communities =
                api::write(Method::POST, "/api/code/communities/enrich", &target).await?;
            report.sections = found
                .communities
                .into_iter()
                .map(|c| {
                    let score = format!("{} · {:.0}%", c.label, c.cohesion * 100.0);
                    let label = match c.enriched_by {
                        Some(source) => format!("{score} · {source}"),
                        None => score,
                    };
                    (label, c.members)
                })
                .collect();
        }
        "plan" => {
            let points: Vec<_> = entries
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .collect();
            let wish = json!({"project_slug": slug, "description": description.trim(), "entry_points": points,
                "scope": scope, "auto_create_plan": create});
            let plan: Implementation =
                api::write(Method::POST, "/api/code/plan-implementation", &wish).await?;
            // A partial creation can also return HTTP 200 without a plan ID.
            if let Some(id) = plan.plan_id {
                let saved = api::get::<PlanWhole>(&format!("/api/plans/{id}")).await;
                if create
                    && saved.is_ok_and(|it| {
                        it.plan.id == id
                            && it.plan.title == plan.summary
                            && it.tasks.len() == plan.phases.len()
                    })
                {
                    report.plan = Some(id);
                } else {
                    report.warning = Some(tr!("front.analysis.unverified"));
                }
            } else if create {
                report.warning = Some(tr!("front.analysis.unverified"));
            }
            report.summary = format!("{} · {}", plan.summary, plan.total_risk);
            for phase in plan.phases {
                let mut lines: Vec<_> = phase
                    .modifications
                    .into_iter()
                    .map(|it| format!("{} · {}", it.file, it.reason))
                    .collect();
                lines.extend(
                    phase
                        .branches
                        .into_iter()
                        .map(|it| format!("{} · {}", it.files.join(", "), it.reason)),
                );
                report.sections.push((
                    format!("{} · {}", phase.phase_number, phase.description),
                    lines,
                ));
            }
            if !plan.test_files.is_empty() {
                report
                    .sections
                    .push((tr!("front.analysis.tests"), plan.test_files));
            }
        }
        _ => return Err(api::Failure::Inconsistent),
    }
    Ok(report)
}

#[component]
pub(super) fn CodeAnalysis(slug: StoredValue<String>) -> impl IntoView {
    let open = RwSignal::new(false);
    administrator().then(|| view! {
        <button type="button" class="vw-bouton vw-bouton--petit" data-code-analysis=slug.get_value()
            on:click=move |_| open.set(true)>{tr!("front.analysis.title")}</button>
        {move || open.get().then(|| view! { <Analyze slug=slug open=open /> })}
    })
}

#[component]
fn Analyze(slug: StoredValue<String>, open: RwSignal<bool>) -> impl IntoView {
    let here = Here::using();
    let task = RwSignal::new("processes".to_owned());
    let scope = RwSignal::new("module".to_owned());
    let description = RwSignal::new(String::new());
    let entries = RwSignal::new(String::new());
    let create = RwSignal::new(false);
    let busy = RwSignal::new(false);
    let error = RwSignal::new(None::<String>);
    let result = RwSignal::new(None::<Report>);
    let locked = move || busy.get() || result.read().is_some();
    let close = Callback::new(move |()| {
        if !busy.get_untracked() {
            open.set(false);
        }
    });
    let execute = move |_| {
        if busy.get_untracked() || result.read_untracked().is_some() || !administrator() {
            return;
        }
        let task = task.get_untracked();
        if task == "plan" && description.read_untracked().trim().is_empty() {
            return error.set(Some(tr!("forms.error.required")));
        }
        let question = calculate(
            slug.get_value(),
            task,
            description.get_untracked(),
            entries.get_untracked(),
            scope.get_untracked(),
            create.get_untracked(),
        );
        busy.set(true);
        error.set(None);
        leptos::task::spawn_local(async move {
            let report = question.await.unwrap_or_else(|why| Report {
                warning: Some(why.said()),
                ..Report::default()
            });
            result.try_set(Some(report));
            busy.try_set(false);
        });
    };
    let tasks = vec![
        Choice::new("processes", tr!("front.analysis.processes")),
        Choice::new("communities", tr!("front.analysis.communities")),
        Choice::new("plan", tr!("front.analysis.plan")),
    ];
    let scopes = vec![
        Choice::new("file", tr!("forms.entityType.file")),
        Choice::new("module", tr!("forms.entityType.module")),
        Choice::new("project", tr!("forms.field.project")),
    ];
    view! {
        <Sheet title=tr!("front.analysis.title") on_close=close actions=move || view! {
            <button type="button" class="vw-bouton" disabled=busy on:click=move |_| close.run(())>
                {move || if result.read().is_some() { tr!("ui.close") } else { tr!("ui.cancel") }}
            </button>
            <button type="button" class="vw-bouton vw-bouton--primaire" disabled=locked on:click=execute>
                {move || if task.get() == "plan" {
                    if create.get() { tr!("plans.dialog.create") } else { tr!("front.catalogPolicy.shadow") }
                } else { tr!("planDetail.header.run") }}
            </button>
        }>
            <p>{tr!("forms.field.project")}" · "{slug.get_value()}</p>
            <fieldset class="po-form" disabled=locked>
                <Select label=tr!("front.upkeep.task") choices=tasks value=task titled=true />
                <div hidden=move || task.get() != "plan">
                    <TextArea label=tr!("forms.field.description") value=description error=error />
                    <TextArea label=tr!("front.analysis.entries") value=entries />
                    {move || entries.read().trim().is_empty().then(|| view! { <p class="po-hint">{tr!("front.analysis.semantic")}</p> })}
                    <Select label=tr!("siteKnowledge.note.scope") choices=scopes value=scope titled=true />
                    <label>
                        <input type="checkbox" prop:checked=create on:change=move |e| create.set(event_target_checked(&e)) />
                        {tr!("front.analysis.persist")}
                    </label>
                </div>
            </fieldset>
            {move || result.get().map(|report| {
                let none = report.sections.is_empty() && report.summary.is_empty() && report.warning.is_none();
                view! {
                    <div data-analysis-report="" role="status">
                        {none.then(|| tr!("front.catalog.empty"))}
                        {report.summary}
                        {report.warning.map(|why| view! { <p role="alert">{why}</p> })}
                        {report.plan.map(|id| view! { <a class="po-link" href=here.one(Concept::Plans, id)>{tr!("forms.entityType.plan")}" · "{id.to_string()}</a> })}
                        {report.sections.into_iter().map(|(label, lines)| view! {
                            <details><summary>{label}</summary>
                                <ol>{lines.into_iter().map(|line| view! {<li>{line}</li>}).collect_view()}</ol>
                            </details>
                        }).collect_view()}
                    </div>
                }
            })}
        </Sheet>
    }
}
