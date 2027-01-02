//! The code of a project: as one sees it from above, what is found in it, what one of its files holds and what is linked to
//! it, and what the analyses say of it.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// A folder of a project, and what is in it: as deep as there is room for, the biggest first.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CodeMap {
    /// From the directory of the project; empty for all of it.
    pub folder: String,
    /// How many files are under it.
    pub files: usize,
    /// Whether the commits of the files were counted: without that, no part says any.
    pub is_counted: bool,
    /// What holds others is before them.
    pub parts: Vec<CodePart>,
    /// Which part imports which one, and how many times: the places of two parts that hold none here, and a count.
    pub links: Vec<[usize; 3]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodePart {
    /// From the directory of the project. For what is left of a folder, that of the folder.
    pub path: String,
    /// The place of the part that holds it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside: Option<usize>,
    pub kind: CodePartKind,
    /// How many files it stands for.
    pub files: usize,
    /// How many functions and types they hold.
    pub symbols: usize,
    /// How many commits changed each of them, on average.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commits: Option<f64>,
    /// How many imports go out of the folder of the map, and how many come from there: no link shows them.
    #[serde(default, skip_serializing_if = "is_nothing")]
    pub outside: [usize; 2],
}

fn is_nothing(outside: &[usize; 2]) -> bool {
    *outside == [0, 0]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodePartKind {
    /// What it holds is after it, or it is too small for that here: one can ask for it alone.
    Folder,
    File,
    /// The small ones of a folder, together.
    Rest,
}

// What is found.

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CodeMatches {
    pub hits: Vec<CodeHit>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CodeHit {
    pub document: CodeFile,
    /// How close it is, from 0 to 1.
    #[serde(default)]
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CodeFile {
    pub path: String,
    pub language: String,
    #[serde(default)]
    pub symbols: Vec<String>,
    #[serde(default)]
    pub signatures: Vec<String>,
    #[serde(default)]
    pub docstrings: String,
    pub project_slug: String,
}

// A file.

/// What a file holds.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FileHolds {
    /// Where the graph keeps it.
    pub path: String,
    pub language: String,
    pub functions: Vec<FunctionOfFile>,
    pub structs: Vec<TypeOfFile>,
    pub traits: Vec<String>,
    pub enums: Vec<String>,
    pub imports: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FunctionOfFile {
    pub name: String,
    pub signature: String,
    pub line: u32,
    pub is_async: bool,
    pub is_public: bool,
    pub complexity: u32,
    pub docstring: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TypeOfFile {
    pub name: String,
    pub line: u32,
    pub is_public: bool,
    pub docstring: Option<String>,
}

/// What a file uses, and what uses it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FileLinks {
    pub imports: Vec<LinkedFile>,
    pub imported_by: Vec<LinkedFile>,
    /// Up to three files away: what a change of it may reach.
    pub impact_radius: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct LinkedFile {
    pub path: String,
    pub language: String,
}

/// A commit that changed a file.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FileChange {
    pub hash: String,
    pub message: String,
    pub author: String,
    pub timestamp: DateTime<Utc>,
    #[serde(default)]
    pub additions: Option<i64>,
    #[serde(default)]
    pub deletions: Option<i64>,
}

/// A file that the same commits changed.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ChangedWith {
    pub path: String,
    pub count: i64,
    pub last_at: Option<String>,
}

/// How much counts on a file, or on a function.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Weight {
    /// None: it was not measured yet.
    #[serde(default)]
    pub risk_level: Option<String>,
    pub metrics: WeightMeasures,
    #[serde(default)]
    pub fabric_metrics: FabricMeasures,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct WeightMeasures {
    #[serde(default)]
    pub pagerank: Option<f64>,
    #[serde(default)]
    pub betweenness: Option<f64>,
    #[serde(default)]
    pub clustering_coefficient: Option<f64>,
    #[serde(default)]
    pub in_degree: i64,
    #[serde(default)]
    pub out_degree: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
pub struct FabricMeasures {
    #[serde(default)]
    pub fabric_community_label: Option<String>,
}

// A function, or a type.

/// Who calls a function, and what it calls.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Calls {
    pub name: String,
    pub defined_in: Vec<FunctionPlace>,
    #[serde(default)]
    pub caller_details: Vec<Call>,
    #[serde(default)]
    pub callee_details: Vec<Call>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FunctionPlace {
    pub file_path: String,
    pub line: u32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Call {
    pub name: String,
    pub file_path: String,
}

/// What a type comes from, and what comes from it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TypeLineage {
    pub parents: Vec<RelatedType>,
    pub children: Vec<RelatedType>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RelatedType {
    pub name: String,
    #[serde(default)]
    pub path: Option<String>,
    /// How many types away.
    #[serde(default)]
    pub depth: Option<u32>,
}

/// What implements a trait, or an interface.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TraitImplementors {
    pub implementors: Vec<Implementor>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Implementor {
    pub type_name: String,
    pub file_path: String,
    pub line: u32,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct InterfaceImplementors {
    pub implementors: Vec<RelatedType>,
}

/// What a type implements.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TraitsOfType {
    pub traits: Vec<TraitOfType>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TraitOfType {
    pub name: String,
    #[serde(default)]
    pub file_path: Option<String>,
    #[serde(default)]
    pub is_external: bool,
}

// How it is laid out.

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Architecture {
    pub total_files: usize,
    pub total_orphan_files: usize,
    pub languages: Vec<Language>,
    pub modules: Vec<Module>,
    pub orphan_files: Vec<String>,
    #[serde(default)]
    pub key_files: Vec<KeyFile>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Language {
    pub language: String,
    pub file_count: usize,
    pub function_count: usize,
    #[serde(default)]
    pub struct_count: usize,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Module {
    pub path: String,
    pub files: usize,
    pub functions: usize,
}

/// A file that many others lean on.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct KeyFile {
    pub path: String,
    pub imports: usize,
    pub dependents: usize,
}

// What the analyses say.

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CodeHealth {
    pub god_function_count: usize,
    pub god_functions: Vec<GodFunction>,
    pub god_function_threshold: usize,
    pub orphan_file_count: usize,
    pub orphan_files: Vec<String>,
    #[serde(default)]
    pub coupling_metrics: Option<Coupling>,
    /// None: they could not be looked for.
    #[serde(default)]
    pub circular_dependencies: Option<Vec<Vec<String>>>,
}

/// One that many functions call, and that calls many.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct GodFunction {
    pub name: String,
    pub file: String,
    pub in_degree: usize,
    pub out_degree: usize,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Coupling {
    pub avg_clustering_coefficient: f64,
    #[serde(default)]
    pub most_coupled_file: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Hotspots {
    pub hotspots: Vec<Hotspot>,
    pub total_files: usize,
}

/// A file that changes a lot.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Hotspot {
    pub path: String,
    pub commit_count: usize,
    pub co_change_count: usize,
    /// From 0 to 1, among the files of the project.
    pub churn_score: f64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct KnowledgeGaps {
    pub knowledge_gaps: Vec<KnowledgeGap>,
    pub total_files: usize,
}

/// A file, and how much is written about it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct KnowledgeGap {
    pub path: String,
    pub note_count: usize,
    pub decision_count: usize,
    pub knowledge_density: f64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Risks {
    pub risk_files: Vec<RiskyFile>,
    pub total_files: usize,
    pub summary: RiskSummary,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RiskSummary {
    pub critical_count: usize,
    pub high_count: usize,
    pub medium_count: usize,
    pub low_count: usize,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RiskyFile {
    pub path: String,
    pub risk_score: f64,
    pub risk_level: String,
    pub factors: RiskFactors,
}

/// What makes a file risky to change, each from 0 to 1.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct RiskFactors {
    pub pagerank: f64,
    pub churn: f64,
    pub knowledge_gap: f64,
    pub betweenness: f64,
}

// The files that go together, and what is done one after the other.

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Communities {
    pub communities: Vec<Community>,
    pub total_files: usize,
}

/// Files that hold together more than with the others.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Community {
    pub id: i64,
    pub label: String,
    pub size: usize,
    pub key_files: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Processes {
    pub processes: Vec<Process>,
}

/// Functions that call one another, from one that nothing calls to one that calls none.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Process {
    pub id: String,
    pub label: String,
    /// The function that begins it, as its file, its name and its line: `src/a.rs:start:12`.
    #[serde(default)]
    pub entry_point: String,
    /// The function that ends it, said the same way.
    #[serde(default)]
    pub terminal: String,
    pub step_count: usize,
}

/// The file and the name in what a process says of a function. A path may itself hold a colon.
pub fn function_of(said: &str) -> Option<(&str, &str)> {
    let (before, line) = said.rsplit_once(':')?;
    line.parse::<u32>().ok()?;
    let (path, name) = before.rsplit_once(':')?;
    (!path.is_empty() && !name.is_empty()).then_some((path, name))
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ProcessSteps {
    pub steps: Vec<ProcessStep>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ProcessStep {
    pub name: String,
    pub file_path: String,
    pub order: i64,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EntryPoints {
    pub entry_points: Vec<EntryPoint>,
}

/// A function that nothing calls, and that calls others.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct EntryPoint {
    pub id: String,
    pub name: String,
    pub file_path: String,
    pub out_degree: usize,
}

/// What an analysis is asked for.
#[derive(Debug, Clone, Serialize)]
pub struct OfProject<'a> {
    pub project_slug: &'a str,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_function_is_said_by_its_file_its_name_and_its_line() {
        assert_eq!(
            function_of("src/a.rs:start:12"),
            Some(("src/a.rs", "start"))
        );
        let elsewhere = function_of("C:/work/a.rs:Store::open:7");
        assert_eq!(elsewhere, Some(("C:/work/a.rs:Store:", "open")));
        for said in ["", "start", "src/a.rs:start", ":start:12", "src/a.rs::12"] {
            assert_eq!(function_of(said), None, "{said}");
        }
    }
}
