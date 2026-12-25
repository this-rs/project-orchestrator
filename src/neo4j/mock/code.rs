//! How the in-memory store follows the calls and the heritage. It keeps a call by the id of the caller and the name of
//! the callee, and a class by its name.

use std::collections::BTreeSet;

use serde_json::{json, Value};
use uuid::Uuid;

use super::MockGraphStore;
use crate::neo4j::models::{FunctionNode, GodFunction, SymbolReferenceNode};

/// A function that a walk through the calls reaches, and the last call that leads to it.
pub(super) struct Call {
    name: String,
    file: String,
    confidence: f64,
    reason: String,
}

impl Call {
    /// Its name, and its file.
    pub(super) fn place(self) -> (String, String) {
        (self.name, self.file)
    }

    pub(super) fn said(self) -> (String, String, f64, String) {
        (self.name, self.file, self.confidence, self.reason)
    }
}

/// A function: its file, and its name.
pub(super) type Place = (String, String);

impl MockGraphStore {
    /// Every call: who, to whom, how sure the analysis is of it, and why.
    pub(super) async fn calls(&self) -> Vec<(Place, Place, f64, String)> {
        let files = self.files.read().await;
        let project_of = |file: &str| files.get(file).and_then(|file| file.project_id);
        let functions = self.functions.read().await;
        let reasons = self.call_reasons.read().await;
        let of = |f: &FunctionNode| (f.file_path.clone(), f.name.clone());
        let mut calls = Vec::new();
        for (id, callees) in self.call_relationships.read().await.iter() {
            if id.starts_with("extends:") || id.starts_with("implements:") {
                continue;
            }
            let caller = functions.get(id).map(of).unwrap_or_else(|| {
                // `file::name`, or `file:name:line`.
                let mut parts = id.split(':').filter(|part| !part.is_empty());
                let file = parts.next().unwrap_or_default();
                let name = parts.find(|part| part.parse::<u32>().is_err());
                (file.into(), name.unwrap_or(file).into())
            });
            for name in callees {
                // That of the same file first, then of the same project.
                let named = functions.values().filter(|f| &f.name == name).map(of);
                let project = project_of(&caller.0);
                let callee = named.min_by_key(|(file, _)| {
                    (file != &caller.0, project_of(file) != project, file.clone())
                });
                let callee = callee.unwrap_or_else(|| (String::new(), name.clone()));
                let told = reasons.get(&(id.clone(), name.clone())).cloned();
                let (confidence, reason) = told.unwrap_or((0.50, "unscored".into()));
                calls.push((caller.clone(), callee, confidence, reason));
            }
        }
        calls.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
        calls
    }

    /// The functions of a project that as many others call, or more: the most called first.
    pub(super) async fn most_called_of(&self, project: Uuid, callers: usize) -> Vec<GodFunction> {
        let calls = self.calls().await;
        let files = self.project_files.read().await;
        let files = files.get(&project).map_or(&[][..], |files| files);
        let functions = self.functions.read().await;
        let its = functions.values().filter(|f| files.contains(&f.file_path));
        let mut most: Vec<GodFunction> = its
            .map(|f| {
                let is_it = |at: &Place| at.0 == f.file_path && at.1 == f.name;
                let by = calls.iter().filter(|(_, callee, ..)| is_it(callee));
                let by: BTreeSet<&Place> = by.map(|(caller, ..)| caller).collect();
                let to = calls.iter().filter(|(caller, ..)| is_it(caller));
                let to: BTreeSet<&Place> = to.map(|(_, callee, ..)| callee).collect();
                GodFunction {
                    name: f.name.clone(),
                    file: f.file_path.clone(),
                    in_degree: by.len(),
                    out_degree: to.len(),
                }
            })
            .filter(|f| f.in_degree >= callers)
            .collect();
        most.sort_by(|a, b| (b.in_degree, &b.file, &b.name).cmp(&(a.in_degree, &a.file, &a.name)));
        most
    }

    /// The files of a project that import nothing, that nothing imports, and that hold no function: by path.
    pub(super) async fn orphans_of(&self, project: Uuid) -> Vec<String> {
        let imports = self.import_relationships.read().await;
        let functions = self.functions.read().await;
        let linked = |file: &String| {
            imports.get(file).is_some_and(|to| !to.is_empty())
                || imports.values().flatten().any(|to| to == file)
                || functions.values().any(|f| f.file_path == *file)
        };
        let files = self.project_files.read().await;
        let files = files.get(&project).into_iter().flatten();
        let mut alone: Vec<String> = files.filter(|file| !linked(file)).cloned().collect();
        alone.sort_unstable();
        alone
    }

    /// The files that import this one, up to `depth` imports away: the nearest first, then by path.
    pub(super) async fn importers(&self, file: &str, depth: u32) -> Vec<String> {
        let imports = self.import_relationships.read().await;
        let (mut level, mut around) = (BTreeSet::from([file.to_string()]), Vec::new());
        for _ in 0..depth {
            let leans = |to: &Vec<String>| to.iter().any(|to| level.contains(to));
            let next = imports.iter().filter(|(_, to)| leans(to));
            let next = next.map(|(from, _)| from.clone());
            let next: BTreeSet<String> = next
                .filter(|from| from != file && !around.contains(from))
                .collect();
            around.extend(next.iter().cloned());
            level = next;
        }
        around
    }

    /// The files whose functions call those of this one.
    pub(super) async fn calling_files(&self, file: &str) -> BTreeSet<String> {
        let calls = self.calls().await.into_iter();
        let calls = calls.filter(|(caller, callee, ..)| callee.0 == file && caller.0 != file);
        calls.map(|(caller, ..)| caller.0).collect()
    }

    /// Who calls the functions of this name (`up`), or what they call, up to `depth` calls away. With a project, both
    /// ends are of it.
    pub(super) async fn calls_around(
        &self,
        name: &str,
        up: bool,
        depth: u32,
        project: Option<Uuid>,
    ) -> Vec<Call> {
        let contained = self.project_files.read().await;
        let contained = project.map(|id| contained.get(&id).cloned().unwrap_or_default());
        let here = |place: &Place| contained.as_ref().is_none_or(|its| its.contains(&place.0));
        let calls = self.calls().await;
        let ends = calls.iter().map(|(caller, callee, confidence, reason)| {
            let (from, to) = if up {
                (callee, caller)
            } else {
                (caller, callee)
            };
            (from, to, *confidence, reason)
        });
        let ends: Vec<_> = ends.collect();
        let starts = ends.iter().map(|(from, ..)| *from);
        let mut level: BTreeSet<&Place> = starts.filter(|at| at.1 == name && here(at)).collect();
        let (mut met, mut around) = (BTreeSet::new(), Vec::new());
        for _ in 0..depth {
            let mut next = BTreeSet::new();
            for (_, to, confidence, reason) in ends.iter().filter(|end| level.contains(end.0)) {
                if !met.insert(*to) {
                    continue;
                }
                next.insert(*to);
                if here(to) {
                    around.push(Call {
                        name: to.1.clone(),
                        file: to.0.clone(),
                        confidence: *confidence,
                        reason: reason.to_string(),
                    });
                }
            }
            level = next;
        }
        around
    }

    /// Where the functions of this name are called from, by file then by line.
    pub(super) async fn calls_of(
        &self,
        name: &str,
        project: Option<Uuid>,
    ) -> Vec<SymbolReferenceNode> {
        let callers = self.calls_around(name, true, 1, project).await;
        let functions = self.functions.read().await;
        let mut called: Vec<_> = callers
            .into_iter()
            .filter_map(|caller| {
                let is_it = |f: &&FunctionNode| f.file_path == caller.file && f.name == caller.name;
                Some(SymbolReferenceNode {
                    line: functions.values().find(is_it)?.line_start,
                    file_path: caller.file,
                    context: format!("called from {}", caller.name),
                    reference_type: "call".to_string(),
                })
            })
            .collect();
        called.sort_by(|a, b| (&a.file_path, a.line).cmp(&(&b.file_path, b.line)));
        called
    }

    /// What a class extends (`up`), or what extends it, up to `most` classes away: the nearest first.
    pub(super) async fn classes_around(&self, name: &str, up: bool, most: u32) -> Vec<Value> {
        let links = self.call_relationships.read().await;
        let structs = self.structs_map.read().await;
        let extends = links.iter().filter_map(|(link, parents)| {
            let child = link.strip_prefix("extends:")?;
            Some(parents.iter().map(move |parent| (child, parent.as_str())))
        });
        let extends: Vec<(&str, &str)> = extends.flatten().collect();
        let (mut level, mut around) = (BTreeSet::from([name]), Vec::new());
        for depth in 1..=most {
            let next = extends.iter().filter_map(|&(child, parent)| {
                let (from, to) = if up { (child, parent) } else { (parent, child) };
                level.contains(from).then_some(to)
            });
            let next: BTreeSet<&str> = next.collect();
            for class in &next {
                let path = structs.values().find(|s| &s.name == class);
                let path = path.map(|s| s.file_path.clone());
                around.push(json!({"name": class, "path": path, "depth": depth}));
            }
            level = next;
        }
        around
    }
}
