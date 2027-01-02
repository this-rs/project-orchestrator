//! What of the code is to be watched: the files that are risky to change and why, those that change the most, those that
//! nobody wrote anything about, and what is wrong in how it holds together.

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::code::{
    CodeHealth, GodFunction, Hotspot, Hotspots, KnowledgeGap, KnowledgeGaps, RiskFactors, Risks,
    RiskyFile,
};
use po_contract::events::EntityType;
use serde::de::DeserializeOwned;

use super::{AT_ONCE, FileRow, Of, inside, more};
use crate::api::{self, with_query};
use crate::live;
use crate::pages::operations::show;
use crate::reading::{Reading, reading};
use crate::ui::{Empty, Fact, Gauge, Gauges, ListGroup, Row, Rows, Section, Tone, icon, percent};
use crate::{tr, trn};

/// How risky it is to change something, as the server says it.
pub fn level(said: &str) -> (Tone, String) {
    match said {
        "critical" => (Tone::Danger, tr!("code.healthTab.levels.critical")),
        "high" => (Tone::Warning, tr!("code.healthTab.levels.high")),
        "medium" => (Tone::Info, tr!("code.healthTab.levels.medium")),
        "low" => (Tone::Success, tr!("code.healthTab.levels.low")),
        other => (Tone::Neutral, other.to_string()),
    }
}

/// What a risk is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Why {
    Central,
    Changes,
    Unknown,
    Passage,
}

impl Why {
    fn says(self) -> String {
        match self {
            Self::Central => tr!("front.code.why.central"),
            Self::Changes => tr!("front.code.why.changes"),
            Self::Unknown => tr!("front.code.why.unknown"),
            Self::Passage => tr!("front.code.why.passage"),
        }
    }
}

/// What makes a file risky, what counts the most first. What is under the half of what it could be is not a reason.
fn reasons(of: &RiskFactors) -> Vec<Why> {
    let mut all = [
        (of.pagerank, Why::Central),
        (of.churn, Why::Changes),
        (of.betweenness, Why::Passage),
        (of.knowledge_gap, Why::Unknown),
    ];
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let all = all.into_iter().filter(|it| it.0 >= 0.5);
    all.map(|it| it.1).collect()
}

/// One of the analyses of a project, as far as `limit`.
fn of_project<T>(of: &Of, what: &'static str, limit: Option<RwSignal<usize>>) -> Reading<T>
where
    T: Clone + DeserializeOwned + PartialEq + Send + Sync + 'static,
{
    let live = live::using();
    let slug = of.slug.clone();
    reading(move || {
        live.follow(EntityType::Project);
        let limit = limit.map(|it| it.get().to_string());
        let query = [("project_slug", Some(&*slug)), ("limit", limit.as_deref())];
        let at = with_query(&format!("/api/code/{what}"), &query);
        async move { api::get(&at).await }
    })
}

#[component]
pub fn Watch(of: Of) -> impl IntoView {
    let first = || RwSignal::new(AT_ONCE);
    let (risky, hot, unknown) = (first(), first(), first());
    let health: Reading<CodeHealth> = of_project(&of, "health", None);
    let risks: Reading<Risks> = of_project(&of, "risk-assessment", Some(risky));
    let hotspots: Reading<Hotspots> = of_project(&of, "hotspots", Some(hot));
    let gaps: Reading<KnowledgeGaps> = of_project(&of, "knowledge-gaps", Some(unknown));
    let of = StoredValue::new(of);

    let numbers = show(health, move |it| {
        view! { <Numbers it=it of=of.get_value() /> }.into_any()
    });
    let wrong = show(health, move |it| {
        view! { <Wrong it=it of=of.get_value() /> }.into_any()
    });
    let summary = move || {
        let it = risks.ready()?.summary;
        let all = [
            (
                Tone::Danger,
                it.critical_count,
                tr!("code.healthTab.critical", n = it.critical_count),
            ),
            (
                Tone::Warning,
                it.high_count,
                tr!("code.healthTab.high", n = it.high_count),
            ),
            (
                Tone::Info,
                it.medium_count,
                tr!("code.healthTab.medium", n = it.medium_count),
            ),
        ];
        let all = all.into_iter().filter(|it| it.1 > 0);
        let all = all.map(|(tone, _, says)| view! { <span class=tone.class()>{says}</span> });
        Some(view! { <p class="po-code-levels">{all.collect_view()}</p> })
    };
    let risks = show(risks, move |it: Risks| {
        let (shown, total) = (it.risk_files.len(), it.total_files);
        if shown == 0 {
            return view! { <Empty title=tr!("code.healthTab.noRisk") says=tr!("front.code.syncFirst") /> }.into_any();
        }
        let row = |it: RiskyFile| {
            let (tone, says) = level(&it.risk_level);
            let why = reasons(&it.factors).into_iter();
            let why = why
                .map(|it| view! { <Fact says=it.says() /> })
                .collect_view();
            view! {
                <FileRow of=of.get_value() path=it.path tone=tone facts=ViewFnOnce::from(move || view! {
                    <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</span>{why}
                }) />
            }
        };
        let rows = it.risk_files.into_iter().map(row).collect_view();
        view! { <Rows label=tr!("code.healthTab.riskAssessment")>{rows}</Rows>{more(shown, total, risky)} }.into_any()
    });
    let hotspots = show(hotspots, move |it: Hotspots| {
        let (shown, total) = (it.hotspots.len(), it.total_files);
        if shown == 0 {
            return view! { <Empty title=tr!("code.healthTab.noHotspots") /> }.into_any();
        }
        let row = |it: Hotspot| {
            let commits = trn!(
                "code.counts.commit.one",
                "code.counts.commit.other",
                it.commit_count
            );
            let with = (it.co_change_count > 0).then(|| {
                trn!(
                    "code.counts.coChange.one",
                    "code.counts.coChange.other",
                    it.co_change_count
                )
            });
            let filled = format!("width:{}", percent(it.churn_score));
            view! {
                <FileRow of=of.get_value() path=it.path facts=ViewFnOnce::from(move || view! {
                    <span class="po-code-heat" aria-hidden="true"><span style=filled></span></span>
                    <Fact drawing=lu::LuGitCommitHorizontal says=commits />
                    {with.map(|says| view! { <Fact says=says /> })}
                }) />
            }
        };
        let rows = it.hotspots.into_iter().map(row).collect_view();
        view! { <Rows label=tr!("code.healthTab.hotspots")>{rows}</Rows>{more(shown, total, hot)} }
            .into_any()
    });
    let gaps = show(gaps, move |it: KnowledgeGaps| {
        let (shown, total) = (it.knowledge_gaps.len(), it.total_files);
        if shown == 0 {
            return view! { <Empty title=tr!("code.healthTab.noKnowledgeGaps") /> }.into_any();
        }
        let row = |it: KnowledgeGap| {
            let notes = trn!(
                "code.counts.note.one",
                "code.counts.note.other",
                it.note_count
            );
            let decisions = trn!(
                "code.counts.decision.one",
                "code.counts.decision.other",
                it.decision_count
            );
            view! { <FileRow of=of.get_value() path=it.path facts=ViewFnOnce::from(move || view! { <Fact says=notes /><Fact says=decisions /> }) /> }
        };
        let rows = it.knowledge_gaps.into_iter().map(row).collect_view();
        view! { <Rows label=tr!("code.healthTab.knowledgeGaps")>{rows}</Rows>{more(shown, total, unknown)} }.into_any()
    });
    view! {
        {numbers}
        <Section title=tr!("code.healthTab.riskAssessment") says=tr!("front.code.riskSays")>{summary}{risks}</Section>
        <Section title=tr!("code.healthTab.hotspots") says=tr!("code.healthTab.hotspotsDescription")>{hotspots}</Section>
        <Section title=tr!("code.healthTab.knowledgeGaps") says=tr!("code.healthTab.knowledgeGapsDescription")>{gaps}</Section>
        {wrong}
    }
}

#[component]
fn Numbers(it: CodeHealth, of: Of) -> impl IntoView {
    let count = |name: String, n: Option<usize>, means: String| {
        let says = match n {
            Some(n) => n.into_any(),
            None => "—".into_any(),
        };
        Gauge {
            name,
            says,
            level: None,
            means,
        }
    };
    let circles = it.circular_dependencies.as_ref().map(Vec::len);
    let coupling = it.coupling_metrics.map(|it| {
        let most = it
            .most_coupled_file
            .map(|it| inside(&it, &of.root).to_string());
        let share = it.avg_clustering_coefficient;
        Gauge {
            name: tr!("code.healthTab.avgCoupling"),
            says: percent(share).into_any(),
            level: Some((
                share,
                if share > 0.5 {
                    Tone::Warning
                } else {
                    Tone::Success
                },
            )),
            means: most
                .map(|file| tr!("code.healthTab.mostCoupled", file = file))
                .unwrap_or_default(),
        }
    });
    let mut all = vec![
        count(
            tr!("code.healthTab.godFunctions"),
            Some(it.god_function_count),
            tr!("code.healthTab.threshold", n = it.god_function_threshold),
        ),
        count(tr!("code.healthTab.circularDeps"), circles, String::new()),
        count(
            tr!("code.healthTab.orphanFiles"),
            Some(it.orphan_file_count),
            String::new(),
        ),
    ];
    all.extend(coupling);
    view! { <div class="po-code-numbers"><Gauges all=all /></div> }
}

/// What is wrong in how the code holds together, folded: one opens what one works on.
#[component]
fn Wrong(it: CodeHealth, of: Of) -> impl IntoView {
    let folded = Signal::stored(false);
    let circles = it.circular_dependencies.unwrap_or_default();
    let counts = [it.god_functions.len(), circles.len(), it.orphan_files.len()];
    if counts == [0; 3] {
        return ().into_any();
    }
    let of = StoredValue::new(of);
    let god = |it: GodFunction| {
        let calls = tr!("code.healthTab.inCount", n = it.in_degree);
        let called = tr!("code.healthTab.outCount", n = it.out_degree);
        view! {
            <FileRow of=of.get_value() path=it.file facts=ViewFnOnce::from(move || view! {
                <code dir="ltr">{it.name}</code><Fact drawing=lu::LuArrowDownToLine says=calls /><Fact drawing=lu::LuArrowUpFromLine says=called />
            }) />
        }
    };
    let gods = it.god_functions.into_iter().map(god).collect_view();
    let circle = |files: Vec<String>| {
        let files = files
            .iter()
            .map(|it| of.with_value(|of| inside(it, &of.root).to_string()));
        let title = files.collect::<Vec<_>>().join(" → ");
        view! { <Row title=title /> }
    };
    let circles = circles.into_iter().map(circle).collect_view();
    let orphan = |path: String| view! { <FileRow of=of.get_value() path=path /> };
    let orphans = it.orphan_files.into_iter().map(orphan).collect_view();
    let group = move |title: String, says: String, n: usize, rows: AnyView| {
        (n > 0).then(
            || view! { <ListGroup title=title says=says count=n open=folded>{rows}</ListGroup> },
        )
    };
    view! {
        <Section title=tr!("front.code.structure") says=tr!("front.code.structureSays")>
            {group(tr!("code.healthTab.godFunctions"), tr!("code.healthTab.godFunctionsDescription"), counts[0], gods.into_any())}
            {group(tr!("code.healthTab.circularDependencies"), String::new(), counts[1], circles.into_any())}
            {group(tr!("code.healthTab.orphanFiles"), tr!("code.healthTab.orphanFilesDescription"), counts[2], orphans.into_any())}
        </Section>
    }
    .into_any()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_risky_for_what_weighs_the_most() {
        let of = RiskFactors {
            pagerank: 0.6,
            churn: 0.9,
            knowledge_gap: 1.0,
            betweenness: 0.1,
        };
        assert_eq!(reasons(&of), [Why::Unknown, Why::Changes, Why::Central]);
        let calm = RiskFactors {
            pagerank: 0.0,
            churn: 0.2,
            knowledge_gap: 0.4,
            betweenness: 0.0,
        };
        assert_eq!(reasons(&calm), []);
    }
}
