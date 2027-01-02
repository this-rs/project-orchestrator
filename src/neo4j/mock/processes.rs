//! How the in-memory store keeps the processes of the code, and finds where one may start.

use std::collections::{BTreeSet, HashMap};

use serde_json::{json, Value};
use uuid::Uuid;

use super::code::Place;
use super::MockGraphStore;
use crate::neo4j::models::{FunctionNode, ProcessNode};

/// A process, and the place that each function has in it.
pub struct KeptProcess {
    process: ProcessNode,
    steps: HashMap<String, u32>,
}

impl KeptProcess {
    /// Its steps in their order: one goes with its function.
    fn steps<'a>(
        &self,
        functions: &HashMap<String, &'a FunctionNode>,
    ) -> Vec<(u32, &'a FunctionNode)> {
        let steps = self.steps.iter();
        let steps = steps.filter_map(|(function, place)| Some((*place, *functions.get(function)?)));
        let mut steps: Vec<_> = steps.collect();
        steps.sort_by_key(|(place, function)| (*place, id_of(function)));
        steps
    }

    fn told(&self, what: &str, of_its_steps: Value) -> Value {
        let process = &self.process;
        json!({
            "id": process.id,
            "label": process.label,
            "process_type": process.process_type,
            "entry_point": process.entry_point_id,
            "terminal": process.terminal_id,
            what: of_its_steps,
        })
    }
}

/// The identifier that the analysis gives to a function.
fn id_of(function: &FunctionNode) -> String {
    let FunctionNode {
        file_path,
        name,
        line_start,
        ..
    } = function;
    format!("{file_path}:{name}:{line_start}")
}

fn by_id(functions: &HashMap<String, FunctionNode>) -> HashMap<String, &FunctionNode> {
    functions.values().map(|f| (id_of(f), f)).collect()
}

impl MockGraphStore {
    /// One that is there already keeps its steps.
    pub(super) async fn keep_processes(&self, processes: &[ProcessNode]) {
        let mut kept = self.processes.write().await;
        for process in processes {
            let before = kept.remove(&process.id);
            let steps = before.map(|kept| kept.steps).unwrap_or_default();
            let process = process.clone();
            kept.insert(process.id.clone(), KeptProcess { process, steps });
        }
    }

    /// A step of a process or of a function that is not there is none.
    pub(super) async fn keep_steps(&self, steps: &[(String, String, u32)]) {
        let functions = self.functions.read().await;
        let functions = by_id(&functions);
        let mut kept = self.processes.write().await;
        for (process, function, place) in steps {
            let process = kept.get_mut(process);
            if let Some(process) = process.filter(|_| functions.contains_key(function)) {
                process.steps.insert(function.clone(), *place);
            }
        }
    }

    /// The longest first.
    pub(super) async fn processes_of(&self, project: Uuid) -> Vec<Value> {
        let functions = self.functions.read().await;
        let functions = by_id(&functions);
        let kept = self.processes.read().await;
        let its = kept
            .values()
            .filter(|kept| kept.process.project_id == Some(project));
        let mut its: Vec<_> = its
            .map(|kept| (kept.steps(&functions).len(), kept))
            .collect();
        its.sort_by(|a, b| (b.0, &b.1.process.id).cmp(&(a.0, &a.1.process.id)));
        let told = its.into_iter();
        told.map(|(steps, kept)| kept.told("step_count", steps.into()))
            .collect()
    }

    pub(super) async fn process_named(&self, id: &str) -> Option<Value> {
        let functions = self.functions.read().await;
        let functions = by_id(&functions);
        let kept = self.processes.read().await;
        let kept = kept.get(id)?;
        let steps = kept.steps(&functions).into_iter().map(|(place, function)| {
            json!({
                "function_id": id_of(function),
                "name": function.name,
                "file_path": function.file_path,
                "order": place,
            })
        });
        Some(kept.told("steps", steps.collect()))
    }

    /// How many there were.
    pub(super) async fn forget_processes_of(&self, project: Uuid) -> usize {
        let mut kept = self.processes.write().await;
        let before = kept.len();
        kept.retain(|_, kept| kept.process.project_id != Some(project));
        before - kept.len()
    }

    /// The functions that nothing calls, and that call others: those that call the most of them first.
    pub(super) async fn entry_points_of(&self, project: Uuid, most: usize) -> Vec<Value> {
        let calls = self.calls().await;
        let files = self.files.read().await;
        let functions = self.functions.read().await;
        let of_project = |f: &&FunctionNode| {
            let file = files.get(&f.file_path);
            file.is_some_and(|file| file.project_id == Some(project))
        };
        let mut entries: Vec<(usize, String, &FunctionNode)> = Vec::new();
        for function in functions.values().filter(of_project) {
            let is_it = |at: &Place| at.0 == function.file_path && at.1 == function.name;
            if calls.iter().any(|(_, callee, ..)| is_it(callee)) {
                continue;
            }
            let called = calls.iter().filter(|(caller, ..)| is_it(caller));
            let called = called.map(|(_, callee, ..)| callee);
            let called: BTreeSet<&Place> = called.filter(|(file, _)| !file.is_empty()).collect();
            if !called.is_empty() {
                entries.push((called.len(), id_of(function), function));
            }
        }
        entries.sort_by(|a, b| (b.0, &b.1).cmp(&(a.0, &a.1)));
        let told = entries
            .into_iter()
            .take(most)
            .map(|(called, id, function)| {
                json!({
                    "name": function.name,
                    "file_path": function.file_path,
                    "id": id,
                    "in_degree": 0,
                    "out_degree": called,
                })
            });
        told.collect()
    }

    /// The calls from a function of the project to another, by their identifiers.
    pub(super) async fn calls_within(&self, project: Uuid) -> Vec<(String, String)> {
        let calls = self.calls().await;
        let contained = self.project_files.read().await;
        let contained = contained.get(&project).map_or(&[][..], |files| files);
        let functions = self.functions.read().await;
        let id = |(file, name): &Place| {
            let function = functions.get(&format!("{file}::{name}"));
            function.filter(|_| contained.contains(file)).map(id_of)
        };
        let ends = calls.iter();
        ends.filter_map(|(caller, callee, ..)| Some((id(caller)?, id(callee)?)))
            .collect()
    }
}
