//! How the in-memory store finds what breaks the rules of a project: `graph::topology` judges it.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::Result;
use uuid::Uuid;

use super::MockGraphStore;
use crate::graph::models::{TopologyRuleType, TopologyViolation};
use crate::graph::topology::{
    self, Forbidden, Scope, CYCLES_TOLD, FARTHEST, LONGEST_CYCLE, NEIGHBOURS_TOLD, TOLD,
};
use crate::neo4j::traits::{AnalyticsStore, ProjectStore};

type Imports = HashMap<String, Vec<String>>;

/// How many imports away the files that this one leads to are: itself too, when they lead back to it.
fn away(imports: &Imports, file: &str, most: usize) -> BTreeMap<String, usize> {
    let (mut away, mut level) = (BTreeMap::new(), BTreeSet::from([file.to_string()]));
    for distance in 1..=most {
        let mut next = BTreeSet::new();
        for from in level {
            let to = imports.get(&from).into_iter().flatten();
            next.extend(
                to.filter(|to| **to != from && !away.contains_key(*to))
                    .cloned(),
            );
        }
        away.extend(next.iter().map(|to| (to.clone(), distance)));
        level = next;
    }
    away
}

impl MockGraphStore {
    pub(super) async fn breaches_of(&self, project: Uuid) -> Result<Vec<TopologyViolation>> {
        let rules = self.list_topology_rules(&project.to_string()).await?;
        let root = self.get_project(project).await?;
        let root = root.and_then(|project| project.expanded_root_path());
        let calls = self.calls().await;
        let files = self.project_files.read().await;
        let files: BTreeSet<&String> = files.get(&project).into_iter().flatten().collect();
        let imports = self.import_relationships.read().await;
        let mut breaches = Vec::new();
        for rule in &rules {
            let scope = Scope::of(rule, root.as_deref())?;
            let sources = files.iter().filter(|file| scope.is_source(file));
            let is_target = |file: &String| files.contains(file) && scope.is_target(file);
            let threshold = topology::threshold_of(rule);
            match rule.rule_type {
                TopologyRuleType::MustNotImport => {
                    let links = sources.flat_map(|from| {
                        let to = away(&imports, from, 1).into_keys().filter(is_target);
                        to.map(move |to| (from, to))
                    });
                    breaches.extend(links.take(TOLD).map(|(from, to)| {
                        let link = Forbidden {
                            relation: "IMPORTS",
                            violator: from,
                            target: &to,
                            functions: None,
                        };
                        topology::forbidden(rule, link)
                    }));
                }
                TopologyRuleType::MustNotCall => {
                    let links = calls.iter().map(|(caller, callee, ..)| (caller, callee));
                    let links = links.filter(|(caller, callee)| {
                        files.contains(&caller.0)
                            && scope.is_source(&caller.0)
                            && is_target(&callee.0)
                    });
                    let mut links: Vec<_> = links.collect();
                    links.sort_by_key(|(caller, callee)| {
                        (&caller.0, &callee.0, &caller.1, &callee.1)
                    });
                    links.dedup();
                    breaches.extend(links.into_iter().take(TOLD).map(|(caller, callee)| {
                        let link = Forbidden {
                            relation: "CALLS",
                            violator: &caller.0,
                            target: &callee.0,
                            functions: Some((&caller.1, &callee.1)),
                        };
                        topology::forbidden(rule, link)
                    }));
                }
                TopologyRuleType::MaxFanOut => {
                    let count = |file| away(&imports, file, 1).len() as i64;
                    let mut many: Vec<_> = sources.map(|file| (count(file), file)).collect();
                    many.retain(|(imports, _)| *imports > threshold);
                    many.sort_by(|a, b| b.cmp(a));
                    let many = many.into_iter().take(TOLD);
                    breaches
                        .extend(many.map(|(n, file)| topology::too_many_imports(rule, file, n)));
                }
                TopologyRuleType::NoCircular => {
                    let back = |file: &String| away(&imports, file, LONGEST_CYCLE).remove(file);
                    let circles = sources.filter_map(|file| Some((back(file)? as i64, file)));
                    let mut circles: Vec<_> = circles.collect();
                    circles.sort_unstable();
                    let circles = circles.into_iter().take(CYCLES_TOLD);
                    breaches.extend(circles.map(|(n, file)| topology::circular(rule, file, n)));
                }
                TopologyRuleType::MaxDistance => {
                    let mut near: Vec<(i64, &String, String)> = Vec::new();
                    for from in sources {
                        let around = away(&imports, from, FARTHEST).into_iter();
                        let around = around.filter(|(to, _)| to != *from && is_target(to));
                        near.extend(around.map(|(to, distance)| (distance as i64, *from, to)));
                    }
                    near.retain(|(distance, ..)| *distance < threshold);
                    near.sort_unstable();
                    let near = near.into_iter().take(NEIGHBOURS_TOLD);
                    breaches.extend(
                        near.map(|(distance, from, to)| {
                            topology::too_near(rule, from, &to, distance)
                        }),
                    );
                }
            }
        }
        Ok(topology::worst_first(breaches))
    }
}
