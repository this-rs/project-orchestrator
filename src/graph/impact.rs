//! What a change to the code may touch, and how risky it is, from what a store knows of it.

use std::collections::BTreeMap;

use super::models::{FusionWeights, MultiSignalScore};

/// Whether a file holds tests: its name says it, or that of a directory it is in, from `root`, that of its project.
pub fn is_test(path: &str, root: Option<&str>) -> bool {
    let inside = root.and_then(|root| path.strip_prefix(root));
    let mut names = inside.unwrap_or(path).rsplit('/');
    let file = names.next().unwrap_or_default();
    let file = file.rsplit_once('.').map_or(file, |(name, _)| name);
    let says = |word: &str| matches!(word, "test" | "tests" | "spec" | "specs");
    words(file).iter().any(|word| says(word)) || names.any(|name| says(name.trim_matches('_')))
}

/// `route_testHelper.spec` says `route`, `test`, `helper` and `spec`.
fn words(name: &str) -> Vec<String> {
    let mut words = vec![String::new()];
    for letter in name.chars() {
        let last = words.last_mut().expect("there is always one");
        if !letter.is_alphanumeric() {
            words.push(String::new());
        } else if letter.is_uppercase() && last.ends_with(char::is_lowercase) {
            words.push(letter.to_lowercase().collect());
        } else {
            last.extend(letter.to_lowercase());
        }
    }
    words
}

/// How far a change goes.
#[derive(Debug, Default)]
pub struct Reach {
    /// What leans on it directly.
    pub callers: usize,
    /// The files that it may touch, near or far.
    pub files: usize,
    /// The communities that these files are in.
    pub communities: usize,
}

#[derive(Debug, PartialEq)]
pub struct Risk {
    pub level: &'static str,
    /// Where it comes from, when the graph has been analysed.
    pub formula: Option<String>,
}

/// How many communities count as all of them.
const COMMUNITIES: usize = 5;

/// How risky a change is: by how much of the code goes through what changes (`betweenness`), how many communities it
/// reaches and how many lean on it; by the counts alone when the graph has not been analysed.
pub fn risk(reach: &Reach, betweenness: Option<f64>, weights: Option<&FusionWeights>) -> Risk {
    let Some(betweenness) = betweenness else {
        let level = match reach.files.max(reach.callers) {
            11.. => "high",
            4.. => "medium",
            _ => "low",
        };
        return Risk {
            level,
            formula: None,
        };
    };
    let weighed = weights.map(|w| [w.bridge, w.co_change, w.structural]);
    let weighed = weighed.filter(|w| w.iter().sum::<f64>() > 0.0);
    let [passage, spread, degree] = weighed.unwrap_or([0.5, 0.3, 0.2]);
    let total = passage + spread + degree;
    let score = ((betweenness * 3.0).clamp(0.0, 1.0) * passage
        + (reach.communities as f64 / COMMUNITIES as f64).min(1.0) * spread
        + (reach.callers as f64 / 20.0).min(1.0) * degree)
        / total;
    let level = match score {
        score if score > 0.7 => "high",
        score if score > 0.3 => "medium",
        _ => "low",
    };
    let bridge = match betweenness {
        betweenness if betweenness > 0.23 => "high",
        betweenness if betweenness > 0.1 => "moderate",
        _ => "low",
    };
    let formula = format!(
        "betweenness={betweenness:.2} ({bridge} bridge), {}/{COMMUNITIES} communities affected, {} callers → \
         score={score:.2}",
        reach.communities, reach.callers,
    );
    Risk {
        level,
        formula: Some(formula),
    }
}

/// What to do before the change.
pub fn advice(tests: &[String], direct: &[String]) -> String {
    let mut advice = Vec::new();
    if !tests.is_empty() {
        advice.push(format!("Run tests in: {}", tests.join(", ")));
    }
    if !direct.is_empty() {
        let first = &direct[..direct.len().min(3)];
        advice.push(format!("Consider reviewing: {}", first.join(", ")));
    }
    if advice.is_empty() {
        return "Nothing in the graph depends on it".to_string();
    }
    advice.join(". ")
}

/// What each signal says around the file that changes.
#[derive(Debug, Default)]
pub struct Signals {
    /// Those that depend on it.
    pub direct: Vec<String>,
    /// Those that do through others.
    pub farther: Vec<String>,
    /// Those that change with it, and how many times.
    pub together: Vec<(String, i64)>,
    /// Those that are close to it in the graph, from 0 to 1.
    pub near: Vec<(String, f64)>,
    /// How much is known of it, from 0 to 1.
    pub knowledge: f64,
    /// How much it counts in the graph.
    pub pagerank: f64,
}

type Scores<'a> = BTreeMap<&'a str, MultiSignalScore>;

/// The score of a file, which `signal` speaks of.
fn of<'a, 'b>(scores: &'b mut Scores<'a>, path: &'a str, signal: &str) -> &'b mut MultiSignalScore {
    let score = scores.entry(path).or_default();
    if !score.signals.iter().any(|known| known == signal) {
        score.signals.push(signal.to_string());
    }
    score
}

/// The files that a change may touch, with what each signal says of them: the most likely first.
pub fn fuse(signals: &Signals, weights: &FusionWeights) -> Vec<(MultiSignalScore, f64)> {
    let mut scores = Scores::new();
    for path in &signals.farther {
        of(&mut scores, path, "structural").structural_score = 0.33;
    }
    for path in &signals.direct {
        of(&mut scores, path, "structural").structural_score = 1.0;
    }
    let most = signals.together.iter().map(|(_, times)| *times).max();
    let most = most.unwrap_or(1).max(1) as f64;
    for (path, times) in &signals.together {
        of(&mut scores, path, "co_change").co_change_score = *times as f64 / most;
    }
    // What is said of the file that changes goes for all those around it.
    for score in scores.values_mut() {
        if signals.knowledge > 0.0 {
            score.knowledge_score = signals.knowledge;
            score.signals.push("knowledge".to_string());
        }
        if signals.pagerank > 0.0 {
            score.pagerank_score = signals.pagerank;
            score.signals.push("pagerank".to_string());
        }
    }
    for (path, near) in &signals.near {
        of(&mut scores, path, "bridge").bridge_score = *near;
    }
    let fused = scores.into_iter().map(|(path, mut score)| {
        score.path = path.to_string();
        score.combined_score = weights.structural * score.structural_score
            + weights.co_change * score.co_change_score
            + weights.knowledge * score.knowledge_score
            + weights.pagerank * score.pagerank_score
            + weights.bridge * score.bridge_score;
        let combined = score.combined_score;
        (score, combined)
    });
    // By path at equal scores: the map gives them so.
    let mut fused: Vec<_> = fused.collect();
    fused.sort_by(|a, b| b.1.total_cmp(&a.1));
    fused
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_holds_tests_when_a_name_says_so_and_not_when_it_contains_the_word() {
        let root = Some("/home/me/tests/latest");
        for path in [
            "tests/api.rs",
            "src/__tests__/page.tsx",
            "src/page.test.ts",
            "src/page.spec.ts",
            "src/api_tests.rs",
            "src/test_helpers.rs",
            "src/main/OrderTest.java",
            "spec/models/order.rb",
        ] {
            assert!(
                is_test(&format!("/home/me/tests/latest/{path}"), root),
                "{path}"
            );
        }
        for path in [
            "src/latest.rs",
            "src/contest/entry.rs",
            "src/attestation.ts",
            "src/lib.rs",
        ] {
            assert!(
                !is_test(&format!("/home/me/tests/latest/{path}"), root),
                "{path}"
            );
        }
        // Without the directory of the project, those above it count too.
        assert!(is_test("/home/me/tests/latest/src/lib.rs", None));
    }

    #[test]
    fn a_change_is_risky_by_what_it_reaches() {
        let reach = |callers, files, communities| Reach {
            callers,
            files,
            communities,
        };
        for (files, level) in [(3, "low"), (4, "medium"), (10, "medium"), (11, "high")] {
            assert_eq!(risk(&reach(0, files, 0), None, None).level, level);
            assert_eq!(risk(&reach(files, 0, 0), None, None).level, level);
        }
        let hub = risk(&reach(20, 9, 5), Some(0.4), None);
        assert_eq!(hub.level, "high");
        let formula =
            "betweenness=0.40 (high bridge), 5/5 communities affected, 20 callers → score=1.00";
        assert_eq!(hub.formula.as_deref(), Some(formula));
        // The weights of a profile move it: here, only the callers count.
        let callers = FusionWeights {
            structural: 1.0,
            co_change: 0.0,
            knowledge: 0.0,
            pagerank: 0.0,
            bridge: 0.0,
        };
        let known = reach(2, 9, 5);
        assert_eq!(risk(&known, Some(0.4), None).level, "high");
        assert_eq!(risk(&known, Some(0.4), Some(&callers)).level, "low");
    }

    #[test]
    fn what_is_near_counts_more_than_what_is_far_and_every_signal_is_told() {
        let named = |paths: &[&str]| paths.iter().map(|path| path.to_string()).collect();
        let signals = Signals {
            direct: named(&["z.rs"]),
            farther: named(&["b.rs", "z.rs"]),
            together: vec![("b.rs".into(), 2), ("c.rs".into(), 4)],
            near: vec![("c.rs".into(), 0.5)],
            knowledge: 0.2,
            pagerank: 0.0,
        };
        let weights = FusionWeights {
            structural: 0.5,
            co_change: 0.2,
            knowledge: 0.1,
            pagerank: 0.1,
            bridge: 0.1,
        };
        let fused = fuse(&signals, &weights);
        let said: Vec<_> = fused
            .iter()
            .map(|(score, _)| (score.path.as_str(), score.signals.join("+")))
            .collect();
        let expected = [
            ("z.rs", "structural+knowledge"),
            ("b.rs", "structural+co_change+knowledge"),
            ("c.rs", "co_change+knowledge+bridge"),
        ];
        assert_eq!(
            said,
            expected.map(|(path, signals)| (path, signals.to_string()))
        );
        let scores: Vec<_> = fused
            .iter()
            .map(|(_, combined)| (combined * 1000.0).round())
            .collect();
        assert_eq!(scores, [520.0, 285.0, 270.0]);
    }

    #[test]
    fn the_advice_says_only_what_there_is() {
        let named = |paths: &[&str]| {
            paths
                .iter()
                .map(|path| path.to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(advice(&[], &[]), "Nothing in the graph depends on it");
        assert_eq!(
            advice(&[], &named(&["a", "b", "c", "d"])),
            "Consider reviewing: a, b, c"
        );
        assert_eq!(
            advice(&named(&["t"]), &named(&["a"])),
            "Run tests in: t. Consider reviewing: a"
        );
    }
}
