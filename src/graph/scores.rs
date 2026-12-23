//! The scores of the files of a project: how much they change, how much is known of them, how risky they
//! are, how central. One implementation for every store: a store counts what it holds, and hands it over.

use crate::analytics::distribution::adaptive_threshold;
use crate::graph::algorithms::{to_linear_percentiles, to_log_percentiles};
use crate::neo4j::models::{
    FileChurnScore, FileKnowledgeDensity, FileRiskScore, ProjectPercentiles, RiskFactors,
};

/// What the commits say of a file.
#[derive(Debug, Clone)]
pub struct History {
    pub path: String,
    pub commits: i64,
    /// Added and removed, all commits together.
    pub lines: i64,
    /// The files that change with it.
    pub partners: i64,
}

/// How much each file changes: its commits, against those of the file that has the most. The most
/// changed first, then the greatest path.
pub fn churn(mut files: Vec<History>) -> Vec<FileChurnScore> {
    files.sort_by(|a, b| (b.commits, &b.path).cmp(&(a.commits, &a.path)));
    let most = files.first().map_or(1, |f| f.commits.max(1));
    let score = |f: History| FileChurnScore {
        churn_score: f.commits as f64 / most as f64,
        path: f.path,
        commit_count: f.commits,
        total_churn: f.lines,
        co_change_count: f.partners,
    };
    files.into_iter().map(score).collect()
}

/// What is linked to a file.
#[derive(Debug, Clone)]
pub struct Knowledge {
    pub path: String,
    pub notes: i64,
    pub decisions: i64,
    /// The energies of its notes, together: a note that nobody uses any more says less.
    pub energy: f64,
}

impl Knowledge {
    fn worth(&self) -> f64 {
        self.energy + 2.0 * self.decisions as f64
    }
}

/// How much is known of each file, from 0 for the one of which the least is to 1 for the one of which the
/// most is; 0 for all of them when they are all worth the same. The best known first, then the greatest
/// path.
pub fn knowledge(mut files: Vec<Knowledge>) -> Vec<FileKnowledgeDensity> {
    files.sort_by(|a, b| {
        let by_worth = b.worth().total_cmp(&a.worth());
        by_worth.then_with(|| b.path.cmp(&a.path))
    });
    let most = files.first().map_or(0.0, Knowledge::worth);
    let least = files.last().map_or(0.0, Knowledge::worth);
    let score = |f: Knowledge| FileKnowledgeDensity {
        knowledge_density: match most > least {
            true => (f.worth() - least) / (most - least),
            false => 0.0,
        },
        path: f.path,
        note_count: f.notes,
        decision_count: f.decisions,
    };
    files.into_iter().map(score).collect()
}

/// What makes a file risky.
#[derive(Debug, Clone)]
pub struct RiskSignals {
    pub path: String,
    pub pagerank: f64,
    pub churn: f64,
    pub density: f64,
    pub betweenness: f64,
}

/// How risky each file is: central, often changed, little known, on the way between others. Its level
/// is its place among the others. The riskiest first, then the least path.
pub fn risk(mut files: Vec<RiskSignals>) -> Vec<FileRiskScore> {
    // Of two files as central, the greatest path has the highest place, whatever order they come in.
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let of = |signal: fn(&RiskSignals) -> f64| files.iter().map(signal).collect::<Vec<f64>>();
    let pageranks = to_log_percentiles(&of(|f| f.pagerank));
    let betweenness = to_linear_percentiles(&of(|f| f.betweenness));
    let centrality = pageranks.into_iter().zip(betweenness);
    let factors = files.iter().zip(centrality);
    let factors: Vec<RiskFactors> = factors
        .map(|(f, (pagerank, betweenness))| RiskFactors {
            pagerank,
            churn: f.churn,
            knowledge_gap: 1.0 - f.density,
            betweenness,
        })
        .collect();
    let score = |f: &RiskFactors| {
        0.3 * f.pagerank + 0.3 * f.churn + 0.25 * f.knowledge_gap + 0.15 * f.betweenness
    };
    let scores: Vec<f64> = factors.iter().map(score).collect();
    let levels = [
        ("critical", adaptive_threshold(&scores, 0.90, 0.75)),
        ("high", adaptive_threshold(&scores, 0.70, 0.50)),
        ("medium", adaptive_threshold(&scores, 0.40, 0.25)),
    ];
    let level = |score: f64| {
        let reached = levels.iter().find(|(_, threshold)| score >= *threshold);
        reached.map_or("low", |(level, _)| level)
    };
    let files = files.into_iter().zip(factors).zip(scores);
    let mut files: Vec<FileRiskScore> = files
        .map(|((f, factors), risk_score)| FileRiskScore {
            path: f.path,
            risk_score,
            risk_level: level(risk_score).to_string(),
            factors,
        })
        .collect();
    files.sort_by(|a, b| {
        let by_risk = b.risk_score.total_cmp(&a.risk_score);
        by_risk.then_with(|| a.path.cmp(&b.path))
    });
    files
}

/// The risks of a project in figures, from the score and the level of each file that has them; `null`
/// when none has.
pub fn risk_summary(risks: &[(f64, Option<String>)]) -> serde_json::Value {
    if risks.is_empty() {
        return serde_json::Value::Null;
    }
    let scores = || risks.iter().map(|(score, _)| *score);
    let of = |level: &str| {
        let of_level = risks.iter().filter(|(_, l)| l.as_deref() == Some(level));
        of_level.count()
    };
    serde_json::json!({
        "files_assessed": risks.len(),
        "avg_risk_score": mean(scores()),
        "max_risk_score": scores().fold(f64::MIN, f64::max),
        "critical_count": of("critical"),
        "high_count": of("high"),
        "medium_count": of("medium"),
        "low_count": of("low"),
    })
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    match values.len() {
        0 => 0.0,
        n => values.sum::<f64>() / n as f64,
    }
}

/// How the page rank and the betweenness of the files that an analysis ranked are distributed, from the
/// two of each file.
pub fn percentiles(files: &[(f64, f64)]) -> ProjectPercentiles {
    let sorted = |of: fn(&(f64, f64)) -> f64| {
        let mut values: Vec<f64> = files.iter().map(of).collect();
        values.sort_by(f64::total_cmp);
        values
    };
    let (pageranks, betweenness) = (sorted(|f| f.0), sorted(|f| f.1));
    let at = |sorted: &[f64], part: f64| {
        let rank = (sorted.len() as f64 * part) as usize;
        sorted.get(rank).copied().unwrap_or(0.0)
    };
    let average = mean(betweenness.iter().copied());
    let variance = mean(betweenness.iter().map(|b| (b - average).powi(2)));
    ProjectPercentiles {
        pagerank_p50: at(&pageranks, 0.5),
        pagerank_p80: at(&pageranks, 0.8),
        pagerank_p95: at(&pageranks, 0.95),
        betweenness_p50: at(&betweenness, 0.5),
        betweenness_p80: at(&betweenness, 0.8),
        betweenness_p95: at(&betweenness, 0.95),
        betweenness_mean: average,
        betweenness_stddev: variance.sqrt(),
    }
}

/// What the context card of a file and the scores say of it.
#[derive(Debug, Clone)]
pub struct Signals {
    pub path: String,
    pub pagerank: f64,
    pub betweenness: f64,
    pub churn: f64,
    pub knowledge: f64,
}

/// The mean of the scores of the ten most central files, each of which fuses five signals; `neighbours`
/// counts the files that one imports and those that import it. 0 when no file is ranked.
pub fn multi_signal(mut files: Vec<Signals>, neighbours: impl Fn(&str) -> usize) -> f64 {
    const CENTRAL: usize = 10;
    const MANY: f64 = 20.0;
    let most = |of: fn(&Signals) -> f64| files.iter().map(of).fold(0.0, f64::max);
    let (pagerank, betweenness) = (most(|f| f.pagerank), most(|f| f.betweenness));
    let part = |value: f64, of: f64| if of > 0.0 { value / of } else { 0.0 };
    files.sort_by(|a, b| {
        let by_rank = b.pagerank.total_cmp(&a.pagerank);
        by_rank.then_with(|| b.path.cmp(&a.path))
    });
    files.truncate(CENTRAL);
    let score = |f: &Signals| {
        0.35 * (neighbours(&f.path) as f64 / MANY).min(1.0)
            + 0.25 * f.churn
            + 0.15 * f.knowledge
            + 0.10 * part(f.pagerank, pagerank)
            + 0.15 * part(f.betweenness, betweenness)
    };
    mean(files.iter().map(score))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "{a} against {b}");
    }

    #[test]
    fn a_file_changes_as_much_as_it_has_commits() {
        let history = |path: &str, commits, lines, partners| History {
            path: path.into(),
            commits,
            lines,
            partners,
        };
        let scores = churn(vec![
            history("a", 1, 10, 0),
            history("b", 4, 50, 3),
            history("c", 4, 7, 1),
            history("d", 0, 0, 0),
        ]);
        let told: Vec<_> = scores
            .iter()
            .map(|s| (s.path.as_str(), s.commit_count, s.churn_score))
            .collect();
        assert_eq!(
            told,
            [("c", 4, 1.0), ("b", 4, 1.0), ("a", 1, 0.25), ("d", 0, 0.0)]
        );
        assert_eq!((scores[1].total_churn, scores[1].co_change_count), (50, 3));
        // A project without a commit.
        assert_eq!(churn(vec![history("a", 0, 0, 0)])[0].churn_score, 0.0);
        assert!(churn(vec![]).is_empty());
    }

    #[test]
    fn what_is_known_of_a_file_is_told_against_the_others() {
        let known = |path: &str, notes, decisions, energy| Knowledge {
            path: path.into(),
            notes,
            decisions,
            energy,
        };
        let scores = knowledge(vec![
            known("none", 0, 0, 0.0),
            // Less than one note that everybody uses: it is still something.
            known("faint", 1, 0, 0.5),
            known("best", 2, 1, 0.5),
        ]);
        let told: Vec<_> = scores
            .iter()
            .map(|s| (s.path.as_str(), s.knowledge_density))
            .collect();
        assert_eq!(told, [("best", 1.0), ("faint", 0.2), ("none", 0.0)]);
        assert_eq!((scores[0].note_count, scores[0].decision_count), (2, 1));
        // All the same: nothing tells them apart.
        let same = knowledge(vec![known("a", 1, 0, 1.0), known("b", 1, 0, 1.0)]);
        assert!(same.iter().all(|s| s.knowledge_density == 0.0));
    }

    #[test]
    fn a_risk_is_a_place_among_the_others() {
        let file = |n: usize| RiskSignals {
            path: format!("f{n}"),
            pagerank: n as f64 / 10.0,
            churn: n as f64 / 10.0,
            density: 1.0 - n as f64 / 10.0,
            betweenness: n as f64,
        };
        let scores = risk((0..10).map(file).collect());
        assert_eq!(scores[0].path, "f9");
        assert_eq!(scores[0].risk_level, "critical");
        assert_eq!(scores[9].path, "f0");
        assert_eq!(scores[9].risk_level, "low");
        near(scores[0].factors.knowledge_gap, 0.9);
        assert!(scores
            .windows(2)
            .all(|w| w[0].risk_score >= w[1].risk_score));
        assert!(risk(vec![]).is_empty());

        // Equals keep their places whatever order they come in.
        let equal = |n: usize| RiskSignals {
            pagerank: 0.5,
            betweenness: 0.0,
            ..file(n)
        };
        let places = |of: Vec<RiskSignals>| {
            let place = |s: FileRiskScore| (s.path, s.factors.pagerank, s.factors.betweenness);
            risk(of).into_iter().map(place).collect::<Vec<_>>()
        };
        let forth = places((0..5).map(equal).collect());
        assert_eq!(forth, places((0..5).rev().map(equal).collect()));

        let told: Vec<_> = scores
            .iter()
            .map(|s| (s.risk_score, Some(s.risk_level.clone())))
            .collect();
        let summary = risk_summary(&told);
        assert_eq!(summary["files_assessed"], 10);
        let counts = ["critical_count", "high_count", "medium_count", "low_count"];
        let counts = counts.map(|c| summary[c].as_u64().unwrap());
        assert_eq!(counts.iter().sum::<u64>(), 10);
        near(
            summary["max_risk_score"].as_f64().unwrap(),
            scores[0].risk_score,
        );
        assert!(risk_summary(&[]).is_null());
    }

    #[test]
    fn the_percentiles_are_those_of_the_ranked_files() {
        let files: Vec<(f64, f64)> = (0..10).map(|n| (n as f64, 2.0 * n as f64)).collect();
        let p = percentiles(&files);
        assert_eq!(
            (p.pagerank_p50, p.pagerank_p80, p.pagerank_p95),
            (5.0, 8.0, 9.0)
        );
        assert_eq!((p.betweenness_p50, p.betweenness_p95), (10.0, 18.0));
        near(p.betweenness_mean, 9.0);
        near(p.betweenness_stddev, 33.0_f64.sqrt());
        let none = percentiles(&[]);
        assert_eq!((none.pagerank_p95, none.betweenness_stddev), (0.0, 0.0));
    }

    #[test]
    fn the_ten_most_central_files_make_the_score() {
        let file = |n: usize| Signals {
            path: format!("f{n:02}"),
            pagerank: n as f64,
            betweenness: 0.0,
            churn: if n < 2 { 1.0 } else { 0.0 },
            knowledge: 0.0,
        };
        // The two that change are the least central of the twelve.
        let score = multi_signal((0..12).map(file).collect(), |_| 40);
        let ranks: f64 = (2..12).map(|n| n as f64 / 11.0).sum::<f64>() / 10.0;
        near(score, 0.35 + 0.10 * ranks);
        assert_eq!(multi_signal(vec![], |_| 0), 0.0);
    }

    #[test]
    fn each_signal_has_its_part_of_the_score() {
        let alone = Signals {
            path: "f".to_string(),
            pagerank: 0.5,
            betweenness: 0.0,
            churn: 0.0,
            knowledge: 0.0,
        };
        let score = |f: Signals, neighbours| multi_signal(vec![f], move |_| neighbours);
        near(score(alone.clone(), 0), 0.10);
        near(score(alone.clone(), 10), 0.10 + 0.175);
        let (churn, knowledge, betweenness) = (1.0, 1.0, 0.25);
        let changes = Signals {
            churn,
            ..alone.clone()
        };
        near(score(changes, 0), 0.10 + 0.25);
        let known = Signals {
            knowledge,
            ..alone.clone()
        };
        near(score(known, 0), 0.10 + 0.15);
        let between = Signals {
            betweenness,
            ..alone
        };
        near(score(between, 0), 0.10 + 0.15);
    }
}
