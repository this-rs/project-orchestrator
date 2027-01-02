//! The rules that the code of a project is held to: which files a rule is about, and what a breach of it
//! says. One implementation for every store: a store finds the links, this judges them.
//!
//! A pattern names a file by its path from the root of the project (`src/api/**`), or by its whole path.
//! The files of the graph have whole paths.

use regex::Regex;

use crate::graph::models::{
    glob_to_regex, TopologyRule, TopologyRuleType, TopologySeverity, TopologyViolation,
};

/// How many breaches of one rule are told: of each kind, and of the cycles.
pub const TOLD: usize = 100;
pub const CYCLES_TOLD: usize = 10;
pub const NEIGHBOURS_TOLD: usize = 50;
/// How far a cycle of imports is looked for, and how far two files may be found near.
pub const LONGEST_CYCLE: usize = 6;
pub const FARTHEST: usize = 10;

/// The relations that a bridge between two files may follow, of those that are asked for: the imports when
/// none of them is known.
pub fn bridge_relations(asked: &[String]) -> Vec<&'static str> {
    const KNOWN: [&str; 6] = [
        "IMPORTS",
        "CALLS",
        "CO_CHANGED",
        "CO_CHANGED_TRANSITIVE",
        "EXTENDS",
        "IMPLEMENTS",
    ];
    let known = KNOWN.into_iter();
    let asked: Vec<&str> = known
        .filter(|known| asked.iter().any(|a| a.eq_ignore_ascii_case(known)))
        .collect();
    match asked.is_empty() {
        true => vec!["IMPORTS"],
        false => asked,
    }
}

/// The regular expression of a pattern, for the files of a project whose root is this. Java reads it as Rust
/// does.
pub fn pattern_in(root: Option<&str>, glob: &str) -> String {
    let pattern = glob_to_regex(glob);
    let root = root.map(|root| root.trim_end_matches('/'));
    match root.filter(|root| !root.is_empty()) {
        Some(root) => format!("^(?:{}/)?{}", regex::escape(root), &pattern[1..]),
        None => pattern,
    }
}

/// The two patterns of a rule, compiled. A pattern that is no expression names nothing.
pub struct Scope {
    source: Regex,
    target: Regex,
}

impl Scope {
    pub fn of(rule: &TopologyRule, root: Option<&str>) -> Result<Self, regex::Error> {
        Ok(Scope {
            source: Regex::new(&pattern_in(root, &rule.source_pattern))?,
            target: Regex::new(&pattern_in(root, target_of(rule)))?,
        })
    }

    pub fn is_source(&self, path: &str) -> bool {
        self.source.is_match(path)
    }

    pub fn is_target(&self, path: &str) -> bool {
        self.target.is_match(path)
    }
}

/// The files that a rule forbids, or asks to be far from: all of them when it does not say.
pub fn target_of(rule: &TopologyRule) -> &str {
    rule.target_pattern.as_deref().unwrap_or("**")
}

/// The number that a rule holds its files to: what is too many imports, or near enough to be too near.
pub fn threshold_of(rule: &TopologyRule) -> i64 {
    let default = match rule.rule_type {
        TopologyRuleType::MaxFanOut => 20,
        _ => 2,
    };
    rule.threshold.map_or(default, i64::from)
}

/// `danger` is from 0 to 1; a warning counts for half of an error.
fn breach(
    rule: &TopologyRule,
    violator: &str,
    target: Option<&str>,
    danger: f64,
    details: String,
) -> TopologyViolation {
    let severity = match rule.severity {
        TopologySeverity::Error => 1.0,
        TopologySeverity::Warning => 0.5,
    };
    TopologyViolation {
        rule_id: rule.id.clone(),
        rule_description: rule.description.clone(),
        rule_type: rule.rule_type.clone(),
        violator_path: violator.to_string(),
        target_path: target.map(str::to_string),
        severity: rule.severity.clone(),
        details,
        violation_score: danger * severity,
    }
}

/// A link that the rule forbids: between two files, or between a function of each.
pub struct Forbidden<'a> {
    pub relation: &'a str,
    pub violator: &'a str,
    pub target: &'a str,
    /// The caller and the callee.
    pub functions: Option<(&'a str, &'a str)>,
}

pub fn forbidden(rule: &TopologyRule, link: Forbidden<'_>) -> TopologyViolation {
    let ends = match link.functions {
        Some((caller, callee)) => (
            format!("{caller} ({})", link.violator),
            format!("{callee} ({})", link.target),
        ),
        None => (link.violator.to_string(), link.target.to_string()),
    };
    let details = format!(
        "{} {} {} (forbidden by rule)",
        ends.0, link.relation, ends.1
    );
    breach(rule, link.violator, Some(link.target), 1.0, details)
}

/// A file that imports more than the rule lets it. Three times as many is as bad as it gets.
pub fn too_many_imports(rule: &TopologyRule, violator: &str, imports: i64) -> TopologyViolation {
    let threshold = threshold_of(rule);
    let over = (imports - threshold) as f64 / threshold as f64;
    let details = format!("{violator} has {imports} imports (threshold: {threshold})");
    breach(rule, violator, None, over.min(2.0) / 2.0, details)
}

/// A file that imports itself through others: the shorter the way, the worse.
pub fn circular(rule: &TopologyRule, violator: &str, shortest: i64) -> TopologyViolation {
    let details =
        format!("{violator} is part of a circular import chain (shortest cycle: {shortest} hops)");
    breach(rule, violator, None, 1.0 / shortest as f64, details)
}

/// Two files nearer by their imports than the rule lets them.
pub fn too_near(
    rule: &TopologyRule,
    source: &str,
    target: &str,
    distance: i64,
) -> TopologyViolation {
    let threshold = threshold_of(rule);
    let near = 1.0 - distance as f64 / threshold as f64;
    let details =
        format!("Distance from {source} to {target} is {distance} (minimum required: {threshold})");
    breach(rule, source, Some(target), near.max(0.0), details)
}

/// The worst first; of equals, in the order they came.
pub fn worst_first(mut breaches: Vec<TopologyViolation>) -> Vec<TopologyViolation> {
    breaches.sort_by(|a, b| b.violation_score.total_cmp(&a.violation_score));
    breaches
}

/// The breaches that these new imports of a file would be, before they are written.
pub fn new_imports(
    rules: &[TopologyRule],
    root: Option<&str>,
    file: &str,
    imports: &[String],
) -> Vec<TopologyViolation> {
    let mut breaches = Vec::new();
    for rule in rules {
        let forbids = matches!(
            rule.rule_type,
            TopologyRuleType::MustNotImport | TopologyRuleType::MustNotCall
        );
        if !forbids {
            continue;
        }
        let scope = match Scope::of(rule, root) {
            Ok(scope) => scope,
            Err(e) => {
                tracing::warn!(rule = %rule.id, error = %e, "a topology rule has a pattern that is no expression");
                continue;
            }
        };
        if !scope.is_source(file) {
            continue;
        }
        for import in imports.iter().filter(|import| scope.is_target(import)) {
            let details = format!(
                "{file} would import {import} which violates rule: {}",
                rule.description
            );
            breaches.push(breach(rule, file, Some(import), 1.0, details));
        }
    }
    worst_first(breaches)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(rule_type: TopologyRuleType, source: &str, target: Option<&str>) -> TopologyRule {
        TopologyRule {
            id: "r".into(),
            project_id: "p".into(),
            rule_type,
            source_pattern: source.into(),
            target_pattern: target.map(Into::into),
            threshold: None,
            severity: TopologySeverity::Error,
            description: "d".into(),
        }
    }

    #[test]
    fn a_pattern_names_a_file_from_the_root_or_whole() {
        let forbids = rule(
            TopologyRuleType::MustNotImport,
            "src/api/**",
            Some("src/neo4j/*.rs"),
        );
        for root in ["/home/me/a.b", "/home/me/a.b/"] {
            let scope = Scope::of(&forbids, Some(root)).unwrap();
            assert!(scope.is_source("src/api/x/y.rs"));
            assert!(scope.is_source("/home/me/a.b/src/api/x.rs"));
            // The dot of the root is a dot, and a root is whole.
            assert!(!scope.is_source("/home/me/a-b/src/api/x.rs"));
            assert!(!scope.is_source("/home/me/a.b/other/src/api/x.rs"));
            assert!(scope.is_target("/home/me/a.b/src/neo4j/client.rs"));
            assert!(!scope.is_target("/home/me/a.b/src/neo4j/deep/client.rs"));
        }
        let whole = rule(TopologyRuleType::NoCircular, "/home/me/**", None);
        let scope = Scope::of(&whole, Some("/home/me/a.b")).unwrap();
        assert!(scope.is_source("/home/me/a.b/src/x.rs") && scope.is_target("anything"));
        for root in [None, Some(""), Some("/")] {
            assert_eq!(pattern_in(root, "src/*"), glob_to_regex("src/*"));
        }
    }

    #[test]
    fn a_new_import_is_judged_before_it_is_written() {
        let mut warns = rule(TopologyRuleType::MustNotCall, "src/**", None);
        warns.severity = TopologySeverity::Warning;
        let rules = [
            warns,
            rule(
                TopologyRuleType::MustNotImport,
                "src/a/**",
                Some("src/b/**"),
            ),
            rule(TopologyRuleType::NoCircular, "**", None),
            rule(TopologyRuleType::MustNotImport, "src/c/**", None),
        ];
        let imports = ["src/b/x.rs", "src/d/x.rs"].map(String::from);
        let breaches = new_imports(&rules, Some("/r"), "/r/src/a/f.rs", &imports);
        let told: Vec<_> = breaches
            .iter()
            .map(|b| (b.target_path.as_deref().unwrap(), b.violation_score))
            .collect();
        assert_eq!(
            told,
            [
                ("src/b/x.rs", 1.0),
                ("src/b/x.rs", 0.5),
                ("src/d/x.rs", 0.5)
            ]
        );
        assert!(new_imports(&rules, Some("/r"), "/r/src/a/f.rs", &[]).is_empty());
    }

    #[test]
    fn a_breach_is_as_bad_as_it_is_far_from_the_rule() {
        let mut many = rule(TopologyRuleType::MaxFanOut, "**", None);
        assert_eq!(too_many_imports(&many, "f", 30).violation_score, 0.25);
        assert_eq!(too_many_imports(&many, "f", 100).violation_score, 1.0);
        many.threshold = Some(0);
        assert_eq!(too_many_imports(&many, "f", 1).violation_score, 1.0);
        let cycle = rule(TopologyRuleType::NoCircular, "**", None);
        assert_eq!(circular(&cycle, "f", 2).violation_score, 0.5);
        let mut far = rule(TopologyRuleType::MaxDistance, "**", None);
        assert_eq!(too_near(&far, "f", "g", 1).violation_score, 0.5);
        far.threshold = Some(4);
        assert_eq!(too_near(&far, "f", "g", 1).violation_score, 0.75);
    }
}
