//! What is known of a project: in numbers, as points that are near when they are alike, how it is, and what to do about it.
//!
//! - `GET  /api/projects/{slug}/intelligence/summary`
//! - `GET  /api/workspaces/{slug}/intelligence/summary`
//! - `GET  /api/projects/{slug}/embeddings/projection`
//! - `GET  /api/projects/{slug}/{health-dashboard,auto-roadmap}`
//!
//! The numbers are read in `graph/overview.rs`, and the points are placed in `graph/projection.rs`.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::routing::get;
use axum::Router;
use chrono::{DateTime, TimeDelta, Utc};
use futures::{stream, StreamExt, TryStreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::Mutex;
use uuid::Uuid;

use super::projects::project;
use super::{read, serve, workspace, Domain, Entity, NoFilter, Read, Resource, Result};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::graph::drawing::each;
use crate::graph::overview::{Known, Overview};
use crate::graph::projection::{Projections, MOST_POINTS};
use crate::neo4j::models::{
    AuditGapsReport, FileRiskScore, HomeostasisReport, HomeostasisSeverity, PlanNode, PlanStatus,
};
use crate::neo4j::{GraphStore, ProgressKind};
use crate::notes::{Note, NoteFilters};
use crate::protocol::{Protocol, RunStatus, TriggerMode, SUPPORTED_SCHEDULES};
use crate::utils::floor_char_boundary;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "overviews",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let store = || state.orchestrator.neo4j_arc();
    let alone = Router::new()
        .route(
            "/api/projects/{slug}/intelligence/summary",
            get(read::<Alone>),
        )
        .with_state(serve(state, Alone(store())));
    let together = Router::new()
        .route(
            "/api/workspaces/{slug}/intelligence/summary",
            get(read::<Together>),
        )
        .with_state(serve(state, Together::new(store())));
    let points = Router::new()
        .route(
            "/api/projects/{slug}/embeddings/projection",
            get(read::<Points>),
        )
        .with_state(serve(
            state,
            Points {
                store: store(),
                projections: Projections::default(),
            },
        ));
    let health = Router::new()
        .route("/api/projects/{slug}/health-dashboard", get(read::<Health>))
        .with_state(serve(state, Health(store())));
    let remedies = Router::new()
        .route("/api/projects/{slug}/auto-roadmap", get(read::<Remedies>))
        .with_state(serve(state, Remedies(store())));
    let routes = alone.merge(together).merge(points);
    vec![Entity::new(
        "overview",
        "overviews",
        routes.merge(health).merge(remedies),
    )]
}

// ============================================================================
// In numbers
// ============================================================================

struct Alone(Arc<dyn GraphStore>);

impl Resource for Alone {
    type Parent = ();
    /// The slug of a project.
    type Id = String;
}

impl Read for Alone {
    type Filter = NoFilter;
    type Answer = Overview;

    async fn read(&self, slug: String, _: NoFilter) -> Result<Overview> {
        let project = project(&*self.0, &slug).await?;
        Ok(Known::read(&*self.0, project.id).await?.told())
    }
}

/// The projects of a workspace. Each asks the store for a dozen things, and the page asks for it at every look: few
/// projects are read at once, and what was read is kept for a while.
struct Together {
    store: Arc<dyn GraphStore>,
    /// How many projects are read at once.
    at_once: usize,
    /// How long what was read is kept.
    kept: Duration,
    /// The last answer for each workspace. Who asks while it is read waits for it, and does not read it again.
    answers: Mutex<HashMap<Uuid, Kept>>,
}

/// An answer, and when it was read.
type Kept = Arc<Mutex<Option<(Instant, WorkspaceOverview)>>>;

impl Together {
    fn new(store: Arc<dyn GraphStore>) -> Self {
        let set = |name: &str| std::env::var(name).ok()?.parse::<u64>().ok();
        let at_once = set("WORKSPACE_INTELLIGENCE_CONCURRENCY").filter(|n| *n > 0);
        let kept = set("WORKSPACE_INTELLIGENCE_TTL_SECS");
        Self {
            store,
            at_once: at_once.unwrap_or(3) as usize,
            kept: Duration::from_secs(kept.unwrap_or(20)),
            answers: Mutex::default(),
        }
    }
}

impl Resource for Together {
    type Parent = ();
    /// The slug of a workspace.
    type Id = String;
}

#[derive(Clone, Serialize)]
struct WorkspaceOverview {
    aggregated: Overview,
    per_project: Vec<ProjectOverview>,
}

#[derive(Clone, Serialize)]
struct ProjectOverview {
    project_id: Uuid,
    project_name: String,
    project_slug: String,
    summary: Overview,
}

impl Read for Together {
    type Filter = NoFilter;
    type Answer = WorkspaceOverview;

    async fn read(&self, slug: String, _: NoFilter) -> Result<WorkspaceOverview> {
        let store = &*self.store;
        let workspace = workspace(store, &slug).await?;
        let its_own = self
            .answers
            .lock()
            .await
            .entry(workspace.id)
            .or_default()
            .clone();
        let mut its_own = its_own.lock().await;
        if let Some((_, known)) = its_own.as_ref().filter(|(at, _)| at.elapsed() < self.kept) {
            return Ok(known.clone());
        }
        let projects = store.list_workspace_projects(workspace.id).await?;
        let known = stream::iter(projects)
            .map(|project| async move {
                let known = Known::read(store, project.id).await?;
                anyhow::Ok((project, known))
            })
            .buffered(self.at_once);
        let known: Vec<_> = known.try_collect().await?;
        let mut together = Known::default();
        let mut per_project = Vec::with_capacity(known.len());
        for (project, known) in known {
            per_project.push(ProjectOverview {
                project_id: project.id,
                project_name: project.name,
                project_slug: project.slug,
                summary: known.told(),
            });
            together = together.and(known);
        }
        let answer = WorkspaceOverview {
            aggregated: together.told(),
            per_project,
        };
        *its_own = Some((Instant::now(), answer.clone()));
        Ok(answer)
    }
}

// ============================================================================
// Its notes, as points
// ============================================================================

/// The synapses and the skills that are drawn, at most.
const MOST_SYNAPSES: usize = 10_000;
const MOST_SKILLS: usize = 1_000;

struct Points {
    store: Arc<dyn GraphStore>,
    projections: Projections,
}

impl Resource for Points {
    type Parent = ();
    /// The slug of a project.
    type Id = String;
}

#[derive(Deserialize)]
struct PointsQuery {
    /// 2, or 3.
    dimensions: Option<usize>,
}

#[derive(Serialize)]
struct PointsResponse {
    points: Vec<Point>,
    synapses: Vec<Synapse>,
    skills: Vec<Cluster>,
    /// Of the embeddings.
    dimensions: usize,
    projection_dimensions: usize,
    method: &'static str,
    /// The points that are shown, at most: as many mean that there are more.
    point_limit: usize,
}

#[derive(Serialize)]
struct Point {
    id: Uuid,
    #[serde(rename = "type")]
    kind: &'static str,
    x: f64,
    y: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    z: Option<f64>,
    energy: f64,
    importance: String,
    tags: Vec<String>,
    content_preview: String,
}

#[derive(Serialize)]
struct Synapse {
    source: Uuid,
    target: Uuid,
    weight: f64,
}

/// A skill, in the middle of its notes.
#[derive(Serialize)]
struct Cluster {
    id: Uuid,
    name: String,
    member_ids: Vec<Uuid>,
    centroid_x: f64,
    centroid_y: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    centroid_z: Option<f64>,
}

impl Read for Points {
    type Filter = PointsQuery;
    type Answer = PointsResponse;

    async fn read(&self, slug: String, asked: PointsQuery) -> Result<PointsResponse> {
        let dimensions = asked.dimensions.unwrap_or(2);
        if !(2..=3).contains(&dimensions) {
            return Err(AppError::BadRequest(
                "dimensions must be 2 or 3".to_string(),
            ));
        }
        let store = &*self.store;
        let project = project(store, &slug).await?.id;
        let notes = store
            .get_note_embeddings_for_project(project, MOST_POINTS)
            .await?;
        let places = self.projections.place(project, dimensions, &notes).await?;
        let of_embeddings = notes.first().map_or(0, |note| note.embedding.len());
        let at: HashMap<Uuid, &Vec<f64>> =
            notes.iter().map(|n| n.id).zip(places.at.iter()).collect();

        let mut synapses = Vec::new();
        for (from, to, weight) in store.get_project_note_synapses(project, 0.0).await? {
            let ends = (Uuid::parse_str(&from), Uuid::parse_str(&to));
            if let (Ok(source), Ok(target)) = ends {
                if at.contains_key(&source) && at.contains_key(&target) {
                    synapses.push(Synapse {
                        source,
                        target,
                        weight,
                    });
                }
            }
        }
        // The strongest come first.
        synapses.truncate(MOST_SYNAPSES);
        let mut clusters = Vec::new();
        let (skills, _) = store
            .list_skills(Some(project), None, MOST_SKILLS, 0)
            .await?;
        let members = each(skills.iter().map(|s| store.get_skill_members(s.id)));
        for (skill, (members, _)) in skills.iter().zip(members.await?) {
            let members = members.iter().map(|note| note.id);
            let members: Vec<Uuid> = members.filter(|id| at.contains_key(id)).collect();
            if members.is_empty() {
                continue;
            }
            let middle = |axis: usize| {
                let sum: f64 = members.iter().map(|id| at[id][axis]).sum();
                sum / members.len() as f64
            };
            clusters.push(Cluster {
                id: skill.id,
                name: skill.name.clone(),
                centroid_x: middle(0),
                centroid_y: middle(1),
                centroid_z: (dimensions == 3).then(|| middle(2)),
                member_ids: members,
            });
        }
        let points = notes
            .into_iter()
            .zip(places.at.iter())
            .map(|(note, at)| Point {
                id: note.id,
                kind: "note",
                x: at[0],
                y: at[1],
                z: at.get(2).copied(),
                energy: note.energy,
                importance: note.importance,
                tags: note.tags,
                content_preview: note.content_preview,
            });
        Ok(PointsResponse {
            points: points.collect(),
            synapses,
            skills: clusters,
            dimensions: of_embeddings,
            projection_dimensions: dimensions,
            method: places.method,
            point_limit: MOST_POINTS,
        })
    }
}

// ============================================================================
// How it is
// ============================================================================

/// The protocol that keeps a project up (`protocol/seed.rs`), and the tag of the reports that it writes.
const UPKEEP: &str = "auto-maintenance";
const REPORT: &str = "health-check";

/// What each part of an answer came to. One that cannot be read does not take the others with it: it is named.
#[derive(Default)]
struct Parts(Vec<&'static str>);

impl Parts {
    fn read<T>(&mut self, part: &'static str, read: anyhow::Result<T>) -> Option<T> {
        read.inspect_err(|error| {
            tracing::warn!(part, %error, "a part of the health of a project cannot be read");
            self.0.push(part);
        })
        .ok()
    }
}

/// The last reports on a project, the latest first.
async fn reports(store: &dyn GraphStore, project: Uuid, most: i64) -> anyhow::Result<Vec<Note>> {
    let asked = NoteFilters {
        tags: Some(vec![REPORT.to_string()]),
        limit: Some(most),
        sort_by: Some("created_at".to_string()),
        sort_order: Some("desc".to_string()),
        ..Default::default()
    };
    Ok(store.list_notes(Some(project), None, &asked).await?.0)
}

/// The protocol that keeps this project up: its own, or the one that is for all.
async fn upkeep(store: &dyn GraphStore, project: Uuid) -> anyhow::Result<Option<Protocol>> {
    let (protocols, _) = store.list_protocols(Some(project), None, 10_000, 0).await?;
    let named = protocols.into_iter().filter(|p| p.name == UPKEEP);
    Ok(named.max_by_key(|p| p.project_id.is_some()))
}

/// The beginning of a text, on `most` bytes.
fn beginning(text: &str, most: usize) -> String {
    match text.len() > most {
        true => format!("{}...", &text[..floor_char_boundary(text, most)]),
        false => text.to_string(),
    }
}

struct Health(Arc<dyn GraphStore>);

impl Resource for Health {
    type Parent = ();
    /// The slug of a project.
    type Id = String;
}

#[derive(Serialize)]
struct HealthResponse {
    homeostasis: Option<Value>,
    audit_gaps: Option<Gaps>,
    risk_top10: Option<Vec<FileRiskScore>>,
    latest_health_report: Option<LastReport>,
    /// `null` when no protocol keeps this project up.
    auto_maintenance_status: Option<Upkeep>,
    /// The parts that could not be read.
    unread: Vec<&'static str>,
    generated_at: String,
}

#[derive(Serialize)]
struct Gaps {
    total_gaps: usize,
    orphan_notes_count: usize,
    skills_without_members_count: usize,
    commits_without_touches_count: usize,
    decisions_without_affects_count: usize,
}

#[derive(Serialize)]
struct LastReport {
    note_id: Uuid,
    created_at: String,
    content_preview: String,
}

#[derive(Serialize)]
struct Upkeep {
    protocol_id: Uuid,
    last_run_id: Option<Uuid>,
    last_run_status: Option<RunStatus>,
    last_run_date: Option<String>,
}

async fn last_upkeep(store: &dyn GraphStore, project: Uuid) -> anyhow::Result<Option<Upkeep>> {
    let Some(protocol) = upkeep(store, project).await? else {
        return Ok(None);
    };
    let (runs, _) = store.list_protocol_runs(protocol.id, None, 1, 0).await?;
    let last = runs.first();
    Ok(Some(Upkeep {
        protocol_id: protocol.id,
        last_run_id: last.map(|run| run.id),
        last_run_status: last.map(|run| run.status),
        last_run_date: last.map(|run| run.started_at.to_rfc3339()),
    }))
}

impl Read for Health {
    type Filter = NoFilter;
    type Answer = HealthResponse;

    async fn read(&self, slug: String, _: NoFilter) -> Result<HealthResponse> {
        let store = &*self.0;
        let project = project(store, &slug).await?.id;
        let (balance, gaps, risks, last, upkeep) = tokio::join!(
            store.compute_homeostasis(project, None),
            store.audit_knowledge_gaps(project),
            store.compute_risk_scores(project),
            reports(store, project, 1),
            last_upkeep(store, project),
        );
        let mut parts = Parts::default();
        let balance = parts.read("homeostasis", balance).map(|balance| {
            let ratio = |r: &crate::neo4j::models::HomeostasisRatio| {
                json!({"name": r.name, "value": r.value, "severity": r.severity,
                       "distance": r.distance_to_equilibrium})
            };
            json!({
                "pain_score": balance.pain_score,
                "ratios": balance.ratios.iter().map(ratio).collect::<Vec<_>>(),
                "recommendations": balance.recommendations,
            })
        });
        let gaps = parts.read("audit_gaps", gaps).map(|gaps| Gaps {
            total_gaps: gaps.total_gaps,
            orphan_notes_count: gaps.orphan_notes_total,
            skills_without_members_count: gaps.skills_without_members_total,
            commits_without_touches_count: gaps.commits_without_touches_total,
            decisions_without_affects_count: gaps.decisions_without_affects_total,
        });
        let risks = parts.read("risk_top10", risks);
        let last = parts.read("latest_health_report", last);
        let last = last.and_then(|last| last.into_iter().next());
        let upkeep = parts.read("auto_maintenance_status", upkeep);
        Ok(HealthResponse {
            homeostasis: balance,
            audit_gaps: gaps,
            risk_top10: risks.map(|risks| risks.into_iter().take(10).collect()),
            latest_health_report: last.map(|note| LastReport {
                note_id: note.id,
                created_at: note.created_at.to_rfc3339(),
                content_preview: beginning(&note.content, 500),
            }),
            auto_maintenance_status: upkeep.flatten(),
            unread: parts.0,
            generated_at: Utc::now().to_rfc3339(),
        })
    }
}

// ============================================================================
// What to do about it
// ============================================================================

struct Remedies(Arc<dyn GraphStore>);

impl Resource for Remedies {
    type Parent = ();
    /// The slug of a project.
    type Id = String;
}

#[derive(Serialize)]
struct RemediesResponse {
    /// The most serious first.
    issues: Vec<Issue>,
    /// The plans of the project that are approved or under way.
    remediation_plans: Vec<UnderWay>,
    /// What the last reports said, the latest first.
    health_trend: Vec<Reported>,
    /// When the protocol that keeps the project up is due, if it has a schedule.
    next_scheduled_run: Option<String>,
    issue_counts: BTreeMap<&'static str, usize>,
    /// The parts that could not be read.
    unread: Vec<&'static str>,
    generated_at: String,
}

#[derive(Serialize)]
struct Issue {
    issue_type: &'static str,
    severity: Severity,
    description: String,
    affected_files: Vec<String>,
    recommended_action: String,
    actionability: Actionability,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
enum Severity {
    Low,
    Medium,
    High,
    Critical,
}

impl Severity {
    fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }
}

/// Who can see to it.
#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Actionability {
    /// The server, by itself.
    AutoFix,
    /// An agent.
    AgentFix,
    HumanRequired,
}

#[derive(Serialize)]
struct UnderWay {
    plan_id: Uuid,
    title: String,
    status: PlanStatus,
    progress_pct: f64,
    task_count: u32,
    completed_count: u32,
}

#[derive(Serialize)]
struct Reported {
    date: String,
    pain_score: Option<f64>,
    total_gaps: Option<i64>,
    content_preview: String,
}

/// The files that are at risk: too much depends on them, or changes in them, for what is known of them.
fn of_risks(risks: Vec<FileRiskScore>) -> impl Iterator<Item = Issue> {
    risks.into_iter().take(20).filter_map(|file| {
        let severity = match file.risk_score {
            score if score >= 0.8 => Severity::Critical,
            score if score >= 0.6 => Severity::High,
            score if score >= 0.4 => Severity::Medium,
            _ => return None,
        };
        let factors = &file.factors;
        let unknown = factors.knowledge_gap >= 0.8;
        let because = [
            unknown.then(|| format!("knowledge_gap={:.2}", factors.knowledge_gap)),
            (factors.churn >= 0.5).then(|| format!("churn={:.2}", factors.churn)),
            (factors.pagerank >= 0.01).then(|| format!("pagerank={:.3}", factors.pagerank)),
        ];
        let score = std::iter::once(format!("score={:.2}", file.risk_score));
        let because: Vec<String> = score.chain(because.into_iter().flatten()).collect();
        let (action, who) = match unknown {
            true => (
                "Add documentation notes and architectural decisions for this file",
                Actionability::AgentFix,
            ),
            false => (
                "Review and consider refactoring to reduce complexity",
                Actionability::HumanRequired,
            ),
        };
        Some(Issue {
            issue_type: "high_risk_file",
            severity,
            description: format!("High-risk file: {} ({})", file.path, because.join(", ")),
            affected_files: vec![file.path],
            recommended_action: action.to_string(),
            actionability: who,
        })
    })
}

/// What nothing is linked to.
fn of_gaps(gaps: AuditGapsReport) -> impl Iterator<Item = Issue> {
    use Actionability::{AgentFix, AutoFix};
    let found = [
        (
            gaps.orphan_notes_total,
            "orphan_notes",
            Severity::Low,
            "orphan notes without linked entities",
            "Link orphan notes to relevant files/functions or archive them",
            AutoFix,
        ),
        (
            gaps.decisions_without_affects_total,
            "unlinked_decisions",
            Severity::Medium,
            "architectural decisions without AFFECTS relations",
            "Add AFFECTS relations to link decisions to impacted files",
            AgentFix,
        ),
        (
            gaps.skills_without_members_total,
            "empty_skills",
            Severity::Low,
            "skills without members (notes/decisions)",
            "Add members to skills or archive empty ones",
            AutoFix,
        ),
        (
            gaps.commits_without_touches_total,
            "commits_without_touches",
            Severity::Low,
            "commits without TOUCHES relations",
            "Run backfill_touches to create missing relations",
            AutoFix,
        ),
    ];
    let found = found.into_iter().filter(|(count, ..)| *count > 0);
    found.map(|(count, issue_type, severity, what, action, who)| Issue {
        issue_type,
        severity,
        description: format!("{count} {what}"),
        affected_files: Vec::new(),
        recommended_action: action.to_string(),
        actionability: who,
    })
}

/// What is out of balance.
fn of_balance(balance: HomeostasisReport) -> Vec<Issue> {
    let mut found = Vec::new();
    if balance.pain_score >= 0.7 {
        found.push(Issue {
            issue_type: "high_pain_score",
            severity: Severity::High,
            description: format!(
                "Homeostasis pain score is {:.2} (threshold: 0.7). System health is degraded.",
                balance.pain_score
            ),
            affected_files: Vec::new(),
            recommended_action: "Run auto-maintenance protocol to address imbalances".to_string(),
            actionability: Actionability::AutoFix,
        });
    }
    for ratio in balance.ratios {
        let far = ratio.distance_to_equilibrium;
        if far < 0.5 {
            continue;
        }
        let severity: HomeostasisSeverity = ratio.severity;
        found.push(Issue {
            issue_type: "homeostasis_imbalance",
            severity: match far >= 0.8 {
                true => Severity::High,
                false => Severity::Medium,
            },
            description: format!(
                "Homeostasis ratio '{}' is out of balance: value={:.2}, distance_to_equilibrium={far:.2}",
                ratio.name, ratio.value
            ),
            affected_files: Vec::new(),
            recommended_action: match ratio.recommendation {
                Some(action) => action,
                None => format!("Address '{}' imbalance: {severity:?}", ratio.name),
            },
            actionability: Actionability::AgentFix,
        });
    }
    found
}

async fn plans_under_way(store: &dyn GraphStore, project: Uuid) -> anyhow::Result<Vec<UnderWay>> {
    let status = ["approved", "in_progress"].map(str::to_string).to_vec();
    let plans = store.list_plans_for_project(project, Some(status), 50, 0);
    let (plans, _) = plans.await?;
    let ids: Vec<Uuid> = plans.iter().map(|plan| plan.id).collect();
    let mut tasks = store.get_progress_batch(ProgressKind::Plan, &ids).await?;
    let told = |plan: PlanNode| {
        let tasks = tasks.remove(&plan.id).unwrap_or_default();
        let done = f64::from(tasks.completed) / f64::from(tasks.total.max(1));
        UnderWay {
            plan_id: plan.id,
            title: plan.title,
            status: plan.status,
            progress_pct: done * 100.0,
            task_count: tasks.total,
            completed_count: tasks.completed,
        }
    };
    Ok(plans.into_iter().map(told).collect())
}

/// When a protocol is due. One that never ran is due now.
fn due(protocol: &Protocol, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    if !matches!(
        protocol.trigger_mode,
        TriggerMode::Scheduled | TriggerMode::Auto
    ) {
        return None;
    }
    let schedule = protocol.trigger_config.as_ref()?.schedule.as_deref()?;
    let every = SUPPORTED_SCHEDULES
        .iter()
        .find(|(name, _)| *name == schedule)?;
    let last = protocol.last_triggered_at;
    Some(last.map_or(now, |last| last + TimeDelta::seconds(every.1)))
}

/// The first number of the first line of a report that says one of these words.
fn number_of(report: &str, words: [&str; 2]) -> Option<f64> {
    let said = |line: &&str| {
        let line = line.to_lowercase();
        words.iter().any(|word| line.contains(word))
    };
    report.lines().filter(said).find_map(|line| {
        let numbers = line.split_whitespace().filter_map(|word| {
            let number = word.trim_matches(|c: char| !c.is_ascii_digit() && c != '.');
            number.trim_end_matches('.').parse::<f64>().ok()
        });
        let mut numbers = numbers;
        numbers.next()
    })
}

impl Read for Remedies {
    type Filter = NoFilter;
    type Answer = RemediesResponse;

    async fn read(&self, slug: String, _: NoFilter) -> Result<RemediesResponse> {
        let store = &*self.0;
        let project = project(store, &slug).await?.id;
        let (balance, gaps, risks, last, plans, upkeep) = tokio::join!(
            store.compute_homeostasis(project, None),
            store.audit_knowledge_gaps(project),
            store.compute_risk_scores(project),
            reports(store, project, 5),
            plans_under_way(store, project),
            upkeep(store, project),
        );
        let mut parts = Parts::default();
        let mut issues = Vec::new();
        issues.extend(parts.read("risks", risks).into_iter().flat_map(of_risks));
        issues.extend(parts.read("gaps", gaps).into_iter().flat_map(of_gaps));
        let balance = parts.read("homeostasis", balance);
        issues.extend(balance.into_iter().flat_map(of_balance));
        issues.sort_by_key(|issue| std::cmp::Reverse(issue.severity));
        let mut counts = BTreeMap::new();
        for issue in &issues {
            *counts.entry(issue.severity.name()).or_insert(0) += 1;
        }
        let last = parts.read("health_trend", last).unwrap_or_default();
        let trend = last.iter().map(|note| Reported {
            date: note.created_at.to_rfc3339(),
            pain_score: number_of(&note.content, ["pain_score", "pain score"])
                .filter(|pain| (0.0..=1.0).contains(pain)),
            total_gaps: number_of(&note.content, ["total_gaps", "total gaps"]).map(|n| n as i64),
            content_preview: beginning(&note.content, 200),
        });
        let now = Utc::now();
        let upkeep = parts.read("next_scheduled_run", upkeep).flatten();
        let next = upkeep.and_then(|protocol| due(&protocol, now));
        Ok(RemediesResponse {
            remediation_plans: parts.read("remediation_plans", plans).unwrap_or_default(),
            health_trend: trend.collect(),
            next_scheduled_run: next.map(|at| at.to_rfc3339()),
            issue_counts: counts,
            unread: parts.0,
            issues,
            generated_at: now.to_rfc3339(),
        })
    }
}
