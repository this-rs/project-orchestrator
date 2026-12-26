//! What is known of a task, for the agent that does it: what it asks, the files that it names, and what is known around.
//!
//! [`ContextBuilder::build_context`] reads it, and [`super::brief`] tells it in words.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::{Context, Result};
use futures::{stream, FutureExt, StreamExt, TryStreamExt};
use uuid::Uuid;

use super::brief;
use crate::chat::enrichment::{EnrichmentInput, EnrichmentPipeline};
use crate::meilisearch::indexes::CodeDocument;
use crate::meilisearch::SearchStore;
use crate::neo4j::models::*;
use crate::neo4j::GraphStore;
use crate::notes::{EntityType, Note, NoteManager, PropagatedNote};
use crate::plan::models::*;
use crate::plan::PlanManager;
use crate::runner::persona::profile_task;
use crate::runner::prompt::StructuredPrompt;

/// Builder for creating rich agent context
pub struct ContextBuilder {
    neo4j: Arc<dyn GraphStore>,
    meili: Arc<dyn SearchStore>,
    plan_manager: Arc<PlanManager>,
    note_manager: Arc<NoteManager>,
}

/// How far what is around a task is looked for.
#[derive(Clone, Copy)]
struct Reach {
    /// The pieces of code, and the past decisions.
    results: usize,
    /// The notes: how many links away, and how relevant they stay.
    depth: u32,
    relevance: f64,
}

const USUAL: Reach = Reach {
    results: 5,
    depth: 2,
    relevance: 0.2,
};
/// For a task that keeps failing: what was found the first times was not enough.
const WIDER: Reach = Reach {
    results: 10,
    depth: 3,
    relevance: 0.1,
};

/// The files of a task of which all is read. Of the others, only that they are in the graph.
const IN_FULL: usize = 12;
/// What is read at once: files of a task, or tasks of a plan.
const AT_ONCE: usize = 4;
/// The decisions that are told of a file.
const DECISIONS_OF_A_FILE: usize = 3;
/// What is told of a piece of code, in characters.
const SNIPPET: usize = 500;

/// A file that a task names.
pub struct NamedFile {
    /// Where the graph has it, or as the task names it when the graph does not have it.
    pub path: String,
    /// What the graph says of it.
    pub known: Option<FileNode>,
}

impl ContextBuilder {
    /// Create a new context builder
    pub fn new(
        neo4j: Arc<dyn GraphStore>,
        meili: Arc<dyn SearchStore>,
        plan_manager: Arc<PlanManager>,
        note_manager: Arc<NoteManager>,
    ) -> Self {
        Self {
            neo4j,
            meili,
            plan_manager,
            note_manager,
        }
    }

    /// Build full context for executing a task
    pub async fn build_context(&self, task_id: Uuid, plan_id: Uuid) -> Result<AgentContext> {
        let details = self.plan_manager.get_task_details(task_id).await?;
        let details = details.with_context(|| format!("Task {task_id} not found"))?;
        let frustration_signals = FrustrationSignals::from_score(details.task.frustration_score);
        let widen = frustration_signals.as_ref().is_some_and(|s| s.widen_search);
        let reach = if widen { WIDER } else { USUAL };

        // Retrieval is scoped to the plan's own projects. Both searches used to
        // run against the WHOLE index: a React card task in the PO Frontend got
        // an eigensolver decision from obrain and replay-buffer code from elun —
        // pure noise in the agent's context, on every plan. A plan with no
        // project gets no retrieval at all rather than a guess from everywhere.
        let projects = self.projects_of(plan_id).await?;
        let slugs: Vec<String> = projects.iter().map(|p| p.slug.clone()).collect();
        let query = task_search_query(&details.task);
        let (task, plan) = (task_id.to_string(), plan_id.to_string());
        let (constraints, target_files, similar_code, related_decisions, its_notes, of_the_plan) =
            tokio::try_join!(
                self.neo4j.get_plan_constraints(plan_id),
                self.files_of(&details, &projects, reach),
                self.search_similar_code(&query, reach.results, &slugs),
                self.search_related_decisions(&query, reach.results, &slugs),
                self.get_notes_for_entity(&EntityType::Task, &task, reach),
                self.get_notes_for_entity(&EntityType::Plan, &plan, reach),
            )?;

        // A note linked to the task comes once through the task and once through its
        // plan: its most relevant copy is kept.
        let mut notes = its_notes;
        notes.extend(of_the_plan);
        dedupe_notes_by_id(&mut notes);

        Ok(AgentContext {
            task: details.task,
            steps: details.steps,
            constraints,
            decisions: details.decisions,
            target_files,
            similar_code,
            related_decisions,
            notes,
            frustration_signals,
            directories: directories(&projects),
        })
    }

    /// The projects that a plan is for.
    pub async fn projects_of(&self, plan_id: Uuid) -> Result<Vec<ProjectNode>> {
        let mut projects = Vec::new();
        for slug in self.neo4j.list_plan_project_slugs(plan_id).await? {
            projects.extend(self.neo4j.get_project_by_slug(&slug).await?);
        }
        Ok(projects)
    }

    // ------------------------------------------------------------------
    // The files of a task
    // ------------------------------------------------------------------

    /// The files that these names are of, once each: a name is from the directory of a project of the plan, or a whole
    /// path. The graph has whole paths only.
    pub async fn files_named(
        &self,
        names: &[String],
        projects: &[ProjectNode],
    ) -> Result<Vec<NamedFile>> {
        let directories = directories(projects);
        let mut seen = HashSet::new();
        let mut files = Vec::new();
        for name in names {
            let name = name.trim().trim_start_matches("./");
            if name.is_empty() {
                continue;
            }
            let mut places = Vec::new();
            if !name.starts_with('/') {
                places.extend(
                    directories
                        .iter()
                        .map(|directory| format!("{directory}/{name}")),
                );
            }
            places.push(name.to_string());
            let mut file = NamedFile {
                path: name.to_string(),
                known: None,
            };
            for place in places {
                if let Some(known) = self.neo4j.get_file(&place).await? {
                    file = NamedFile {
                        path: place,
                        known: Some(known),
                    };
                    break;
                }
            }
            if seen.insert(file.path.clone()) {
                files.push(file);
            }
        }
        Ok(files)
    }

    /// The files that a task says it touches, then those that it is known to have changed.
    async fn files_of(
        &self,
        details: &TaskDetails,
        projects: &[ProjectNode],
        reach: Reach,
    ) -> Result<Vec<FileContext>> {
        let names = [&details.task.affected_files[..], &details.modifies_files].concat();
        let files = self.files_named(&names, projects).await?;
        // Boxed, one by one: the compiler loses who a stream borrows from when it goes from a thread to another.
        let mut read = Vec::new();
        for (rank, file) in files.into_iter().enumerate() {
            read.push(self.about(file, rank < IN_FULL, reach).boxed());
        }
        stream::iter(read).buffered(AT_ONCE).try_collect().await
    }

    async fn about(&self, file: NamedFile, in_full: bool, reach: Reach) -> Result<FileContext> {
        let NamedFile { path, known } = file;
        let mut told = FileContext {
            language: known
                .as_ref()
                .map_or_else(String::new, |f| f.language.clone()),
            path,
            symbols: Vec::new(),
            dependent_files: Vec::new(),
            dependencies: Vec::new(),
            notes: Vec::new(),
            decisions: Vec::new(),
        };
        if known.is_none() || !in_full {
            return Ok(told);
        }
        let (symbols, dependents, imports, notes, decisions) = tokio::try_join!(
            self.neo4j.get_file_symbol_names(&told.path),
            self.neo4j.find_dependent_files(&told.path, 3, None),
            self.neo4j.get_file_direct_imports(&told.path),
            self.get_notes_for_entity(&EntityType::File, &told.path, reach),
            self.neo4j.get_decisions_affecting("File", &told.path, None),
        )?;
        // In order: the same task is told in the same words each time.
        let in_order = |mut names: Vec<String>| {
            names.sort_unstable();
            names.dedup();
            names
        };
        told.symbols = [
            symbols.functions,
            symbols.structs,
            symbols.traits,
            symbols.enums,
        ]
        .map(in_order)
        .concat();
        told.dependent_files = in_order(dependents);
        told.dependencies = in_order(imports.into_iter().map(|import| import.path).collect());
        told.notes = notes;
        told.decisions = decisions;
        told.decisions.truncate(DECISIONS_OF_A_FILE);
        Ok(told)
    }

    // ------------------------------------------------------------------
    // What is known around
    // ------------------------------------------------------------------

    /// Get notes for an entity (direct + propagated)
    async fn get_notes_for_entity(
        &self,
        entity_type: &EntityType,
        entity_id: &str,
        reach: Reach,
    ) -> Result<Vec<ContextNote>> {
        let (depth, relevance) = (reach.depth, reach.relevance);
        let found = self
            .note_manager
            .get_context_notes(entity_type, entity_id, depth, relevance)
            .await?;
        let direct = found.direct_notes.iter();
        let direct = direct.map(|note| a_note(note, note.scope.to_string(), None));
        let around = found.propagated_notes.into_iter();
        let around = around.map(|found: PropagatedNote| {
            a_note(
                &found.note,
                found.source_entity,
                Some(found.relevance_score),
            )
        });
        Ok(direct.chain(around).collect())
    }

    /// Search for similar code, restricted to the given projects.
    ///
    /// Each project is searched separately (the index takes one project filter),
    /// then hits are merged by score. No project → no results: an unscoped search
    /// returns whatever is closest anywhere on the machine, which is how unrelated
    /// repositories ended up in task prompts.
    async fn search_similar_code(
        &self,
        query: &str,
        limit: usize,
        project_slugs: &[String],
    ) -> Result<Vec<CodeReference>> {
        let mut references: Vec<CodeReference> = Vec::new();
        for slug in project_slugs {
            let hits = self
                .meili
                .search_code_with_scores(query, limit, None, Some(slug), None)
                .await?;
            references.extend(hits.into_iter().map(|hit| CodeReference {
                snippet: snippet(&hit.document),
                path: hit.document.path,
                relevance: hit.score as f32,
            }));
        }

        Ok(merge_code_references(references, limit))
    }

    /// Search past decisions, restricted to the given projects.
    ///
    /// Decisions carry no score, so per-project results are interleaved rather
    /// than concatenated — otherwise the alphabetically first project would take
    /// every slot and a backend task on a frontend+backend plan would only ever
    /// see frontend decisions.
    async fn search_related_decisions(
        &self,
        query: &str,
        limit: usize,
        project_slugs: &[String],
    ) -> Result<Vec<DecisionNode>> {
        let mut per_project: Vec<Vec<DecisionNode>> = Vec::new();
        for slug in project_slugs {
            per_project.push(
                self.plan_manager
                    .search_decisions(query, limit, Some(slug))
                    .await?,
            );
        }
        Ok(interleave_decisions(per_project, limit))
    }

    // ------------------------------------------------------------------
    // What is told of it
    // ------------------------------------------------------------------

    /// The prompt of a task, section by section, with what the pipeline of the conversations finds and what its sender
    /// adds.
    ///
    /// `project_slug` and `project_id` say where the pipeline looks.
    pub async fn build_enriched_context(
        &self,
        task_id: Uuid,
        plan_id: Uuid,
        pipeline: Option<&EnrichmentPipeline>,
        project_slug: Option<&str>,
        project_id: Option<Uuid>,
        custom_sections: Vec<String>,
    ) -> Result<StructuredPrompt> {
        let context = self.build_context(task_id, plan_id).await?;
        let mut told = brief::of(&context);
        if let Some(pipeline) = pipeline {
            let input = EnrichmentInput {
                message: task_search_query(&context.task),
                session_id: Uuid::new_v4(), // ephemeral session for enrichment
                project_slug: project_slug.map(|s| s.to_string()),
                project_id,
                cwd: None,
                protocol_run_id: None,
                protocol_state: None,
                excluded_note_ids: Default::default(),
                restricted_content: false,
                reasoning_path_tracker: None,
            };
            let found = pipeline.execute(&input).await;
            if found.has_content() {
                told = told.with_enrichment(found.render());
            }
        }
        for custom in custom_sections {
            told = told.with_custom(custom);
        }
        Ok(told.build_structured())
    }

    /// Prepares a task: the prompt that a run would send is kept on the task, with the profile of who should do it, for who
    /// looks at it before. The run builds it again: a constraint or a decision may have come since.
    pub async fn enrich_task(&self, task_id: Uuid, plan_id: Uuid) -> Result<EnrichmentResult> {
        let context = self.build_context(task_id, plan_id).await?;
        let persona = serde_json::to_string(&profile_task(&context.task, context.steps.len()))?;
        let prompt = brief::of(&context).build();
        let files = context.target_files.iter();
        let summary = serde_json::json!({
            "constraints_count": context.constraints.len(),
            "steps_count": context.steps.len(),
            "target_files": files.map(|f| &f.path).collect::<Vec<_>>(),
            "similar_code_count": context.similar_code.len(),
            "related_decisions_count": context.related_decisions.len(),
            "notes_count": context.notes.len(),
        });
        let summary = summary.to_string();
        self.neo4j
            .update_task_enrichment(task_id, Some(&summary), Some(&persona), Some(&prompt))
            .await?;
        Ok(EnrichmentResult {
            task_id,
            persona,
            prompt_len: prompt.len(),
            execution_context: summary,
        })
    }

    async fn prepared(&self, task: Uuid, plan: Uuid) -> Result<EnrichmentResult, String> {
        let prepared = self.enrich_task(task, plan).await;
        prepared.map_err(|error| format!("{task}: {error:#}"))
    }

    /// Prepares the tasks of a plan that are still to do. One that cannot be prepared does not stop the others.
    pub async fn enrich_plan(&self, plan_id: Uuid) -> Result<PlanEnrichmentResult> {
        let tasks = self.neo4j.get_plan_tasks(plan_id).await?;
        let total_tasks = tasks.len();
        let mut preparing = Vec::new();
        for task in tasks {
            if task.status != TaskStatus::Completed {
                preparing.push(self.prepared(task.id, plan_id).boxed());
            }
        }
        let prepared: Vec<_> = stream::iter(preparing).buffered(AT_ONCE).collect().await;
        let to_do = prepared.len();
        let (mut results, mut errors) = (Vec::new(), Vec::new());
        for prepared in prepared {
            match prepared {
                Ok(result) => results.push(result),
                Err(error) => {
                    tracing::warn!("Failed to prepare task {error}");
                    errors.push(error);
                }
            }
        }
        Ok(PlanEnrichmentResult {
            plan_id,
            total_tasks,
            already_done: total_tasks - to_do,
            enriched: results.len(),
            failed: errors.len(),
            results,
            errors,
        })
    }
}

/// Result of enriching a single task.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EnrichmentResult {
    pub task_id: Uuid,
    pub persona: String,
    pub prompt_len: usize,
    pub execution_context: String,
}

/// Result of enriching all tasks in a plan.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PlanEnrichmentResult {
    pub plan_id: Uuid,
    pub total_tasks: usize,
    /// Those that are done: nobody will send their prompt.
    pub already_done: usize,
    pub enriched: usize,
    pub failed: usize,
    pub results: Vec<EnrichmentResult>,
    pub errors: Vec<String>,
}

// ============================================================================
// Standalone utilities
// ============================================================================

/// Where the code of these projects is.
pub fn directories(projects: &[ProjectNode]) -> Vec<String> {
    let its = projects.iter().map(|p| crate::expand_tilde(&p.root_path));
    let its = its.map(|directory| directory.trim_end_matches('/').to_string());
    its.filter(|directory| !directory.is_empty()).collect()
}

fn a_note(note: &Note, source_entity: String, relevance: Option<f64>) -> ContextNote {
    ContextNote {
        id: note.id,
        note_type: note.note_type.to_string(),
        content: note.content.clone(),
        importance: note.importance.to_string(),
        source_entity,
        propagated: relevance.is_some(),
        relevance_score: relevance.unwrap_or(1.0),
    }
}

/// What a file says of itself, or the signatures of its functions when it says nothing.
fn snippet(file: &CodeDocument) -> String {
    let told = match file.docstrings.trim().is_empty() {
        true => file.signatures.join("\n"),
        false => file.docstrings.clone(),
    };
    told.chars().take(SNIPPET).collect()
}

/// Pre-read affected files and format them as markdown code blocks.
///
/// Gives runner-spawned agents immediate file context so they can start coding
/// without spending turns on file discovery. Limits:
/// - Max `max_files` files (default 5)
/// - Max `max_lines` lines per file (default 200)
/// - Skips files > 500 lines (too large for prompt injection)
/// - Resolves relative paths against `cwd`
pub async fn pre_read_affected_files(
    cwd: &str,
    files: &[String],
    max_files: usize,
    max_lines: usize,
) -> String {
    use std::path::PathBuf;
    use tokio::fs;

    if files.is_empty() {
        return String::new();
    }

    let mut output = String::from("## Current File Contents\n\n");
    let mut files_read = 0;

    for file_path in files {
        if files_read >= max_files {
            output.push_str(&format!(
                "_({} more files not shown)_\n",
                files.len() - files_read
            ));
            break;
        }

        // Resolve path: if relative, prepend cwd
        let full_path = if file_path.starts_with('/') {
            PathBuf::from(file_path)
        } else {
            PathBuf::from(cwd).join(file_path)
        };

        match fs::read_to_string(&full_path).await {
            Ok(content) => {
                let lines: Vec<&str> = content.lines().collect();

                // Skip files that are too large
                if lines.len() > 500 {
                    output.push_str(&format!(
                        "### `{}`\n_({} lines — too large, read it yourself)_\n\n",
                        file_path,
                        lines.len()
                    ));
                    files_read += 1;
                    continue;
                }

                // Detect language from extension
                let lang = full_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|ext| match ext {
                        "rs" => "rust",
                        "ts" | "tsx" => "typescript",
                        "js" | "jsx" => "javascript",
                        "py" => "python",
                        "go" => "go",
                        "java" => "java",
                        "toml" => "toml",
                        "yaml" | "yml" => "yaml",
                        "json" => "json",
                        "md" => "markdown",
                        other => other,
                    })
                    .unwrap_or("");

                let truncated = lines.len() > max_lines;
                let display_lines = if truncated {
                    &lines[..max_lines]
                } else {
                    &lines[..]
                };

                output.push_str(&format!("### `{}`\n```{}\n", file_path, lang));
                for line in display_lines {
                    output.push_str(line);
                    output.push('\n');
                }
                output.push_str("```\n");
                if truncated {
                    output.push_str(&format!(
                        "_(truncated at {} lines, {} total)_\n",
                        max_lines,
                        lines.len()
                    ));
                }
                output.push('\n');
                files_read += 1;
            }
            Err(_) => {
                // File doesn't exist or can't be read — skip silently
                output.push_str(&format!(
                    "### `{}`\n_(file not found or unreadable)_\n\n",
                    file_path
                ));
                files_read += 1;
            }
        }
    }

    output
}

/// Search text for a task: title and description together.
///
/// The description alone is often a paragraph of rationale; the title names the
/// thing being built, which is what similar code and past decisions match on.
fn task_search_query(task: &TaskNode) -> String {
    match task
        .title
        .as_deref()
        .map(str::trim)
        .filter(|t| !t.is_empty())
    {
        Some(title) => format!("{} {}", title, task.description),
        None => task.description.clone(),
    }
}

/// Remove every repeated note id, keeping the most relevant copy.
///
/// Not `dedup_by_key`: that only drops CONSECUTIVE repeats, and after a sort by
/// relevance two copies of one note are not guaranteed to be neighbours.
fn dedupe_notes_by_id(notes: &mut Vec<ContextNote>) {
    notes.sort_by(|a, b| {
        b.relevance_score
            .partial_cmp(&a.relevance_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut seen = std::collections::HashSet::new();
    notes.retain(|n| seen.insert(n.id));
}

/// Merge per-project code hits: best score first, one entry per path.
fn merge_code_references(mut refs: Vec<CodeReference>, limit: usize) -> Vec<CodeReference> {
    refs.sort_by(|a, b| {
        b.relevance
            .partial_cmp(&a.relevance)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut seen = std::collections::HashSet::new();
    refs.retain(|r| seen.insert(r.path.clone()));
    refs.truncate(limit);
    refs
}

/// Interleave per-project decision lists (they carry no score to merge on),
/// dropping repeats, so each project gets a fair share of the slots.
fn interleave_decisions(per_project: Vec<Vec<DecisionNode>>, limit: usize) -> Vec<DecisionNode> {
    let mut iters: Vec<_> = per_project.into_iter().map(|v| v.into_iter()).collect();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    loop {
        let mut progressed = false;
        for it in iters.iter_mut() {
            if out.len() >= limit {
                return out;
            }
            if let Some(d) = it.next() {
                progressed = true;
                if seen.insert(d.id) {
                    out.push(d);
                }
            }
        }
        if !progressed {
            return out;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neo4j::mock::MockGraphStore;
    use crate::test_helpers::{test_decision, test_note, test_plan, test_project, test_task};

    fn a_context_note(
        note_type: &str,
        content: &str,
        importance: &str,
        propagated: bool,
    ) -> ContextNote {
        ContextNote {
            id: Uuid::new_v4(),
            note_type: note_type.to_string(),
            content: content.to_string(),
            importance: importance.to_string(),
            source_entity: "file:src/main.rs".to_string(),
            propagated,
            relevance_score: if propagated { 0.7 } else { 1.0 },
        }
    }

    fn a_builder() -> (Arc<MockGraphStore>, ContextBuilder) {
        let graph = Arc::new(MockGraphStore::new());
        let store: Arc<dyn GraphStore> = graph.clone();
        let search: Arc<dyn SearchStore> =
            Arc::new(crate::meilisearch::mock::MockSearchStore::new());
        let plans = PlanManager::new(store.clone(), search.clone());
        let notes = NoteManager::new(store.clone(), search.clone());
        let builder = ContextBuilder::new(store, search, Arc::new(plans), Arc::new(notes));
        (graph, builder)
    }

    /// A plan of a project that has two files, one that imports the other, and the task that this makes.
    async fn a_task_of(graph: &MockGraphStore, task: TaskNode) -> (ProjectNode, Uuid) {
        let mut project = test_project();
        project.root_path = "/code/app".into();
        graph.create_project(&project).await.unwrap();
        let mut plan = test_plan();
        plan.project_id = None;
        graph.create_plan(&plan).await.unwrap();
        graph
            .link_plan_to_project(plan.id, project.id)
            .await
            .unwrap();
        graph.create_task(plan.id, &task).await.unwrap();
        for name in ["lib", "user"] {
            let file = FileNode {
                path: format!("/code/app/src/{name}.rs"),
                language: "rust".into(),
                hash: "h".into(),
                last_parsed: chrono::Utc::now(),
                project_id: Some(project.id),
            };
            graph.upsert_file(&file).await.unwrap();
            graph
                .link_file_to_project(&file.path, project.id)
                .await
                .unwrap();
        }
        graph
            .create_import_relationship("/code/app/src/user.rs", "/code/app/src/lib.rs", "crate")
            .await
            .unwrap();
        (project, plan.id)
    }

    #[tokio::test]
    async fn the_files_of_a_task_are_told_before_anybody_changed_them() {
        let (graph, builder) = a_builder();
        let lib = "/code/app/src/lib.rs";
        let names = ["src/lib.rs", "./src/lib.rs", lib, " ", "src/new.rs"];
        let mut task = test_task();
        task.affected_files = names.map(String::from).to_vec();
        let (project, plan) = a_task_of(&graph, task.clone()).await;
        let note = test_note(project.id, crate::notes::NoteType::Gotcha, "Mind the lock");
        graph.create_note(&note).await.unwrap();
        graph
            .link_note_to_entity(note.id, &EntityType::File, lib, None, None)
            .await
            .unwrap();
        let decision = test_decision("One lock", "Two were out of step");
        graph.create_decision(task.id, &decision).await.unwrap();
        graph
            .add_decision_affects(decision.id, "File", lib, None)
            .await
            .unwrap();

        let context = builder.build_context(task.id, plan).await.unwrap();
        let paths: Vec<&str> = context.target_files.iter().map(|f| &*f.path).collect();
        assert_eq!(
            paths,
            [lib, "src/new.rs"],
            "once each, where the graph has them"
        );
        let [known, unknown] = &context.target_files[..] else {
            panic!("{paths:?}");
        };
        assert_eq!(known.language, "rust");
        assert_eq!(known.dependent_files, ["/code/app/src/user.rs"]);
        assert_eq!(known.notes[0].content, "Mind the lock");
        assert_eq!(known.decisions[0].description, "One lock");
        assert_eq!(unknown.language, "");

        // Prepared, the task keeps the prompt that says it.
        builder.enrich_task(task.id, plan).await.unwrap();
        let kept = graph.get_task(task.id).await.unwrap().unwrap();
        let kept = kept.prompt_cache.unwrap();
        for told in ["src/lib.rs", "src/user.rs", "Mind the lock", "One lock"] {
            assert!(kept.contains(told), "{told} is not in {kept}");
        }
        assert!(!kept.contains("/code/app/"), "{kept}");
    }

    #[tokio::test]
    async fn only_the_first_files_of_a_task_are_read_in_full() {
        let (graph, builder) = a_builder();
        let mut task = test_task();
        let others = (0..IN_FULL).map(|n| format!("src/new_{n}.rs"));
        task.affected_files = others.chain(["src/lib.rs".to_string()]).collect();
        let (_, plan) = a_task_of(&graph, task.clone()).await;
        let context = builder.build_context(task.id, plan).await.unwrap();
        let last = context.target_files.last().unwrap();
        assert_eq!(
            (&*last.path, &*last.language),
            ("/code/app/src/lib.rs", "rust")
        );
        assert!(last.dependent_files.is_empty());
    }

    #[tokio::test]
    async fn more_is_looked_for_around_a_task_that_keeps_failing() {
        let (graph, builder) = a_builder();
        let calm = test_task();
        let (project, plan) = a_task_of(&graph, calm.clone()).await;
        let failing = TaskNode {
            id: Uuid::new_v4(),
            frustration_score: 0.7,
            ..calm.clone()
        };
        graph.create_task(plan, &failing).await.unwrap();
        for n in 0..12 {
            let says = task_search_query(&calm);
            let file = code_doc(&format!("src/{n}.rs"), &project.slug, &says);
            builder.meili.index_code(&file).await.unwrap();
        }
        for (task, found) in [(&calm, 5), (&failing, 10)] {
            let context = builder.build_context(task.id, plan).await.unwrap();
            assert_eq!(context.similar_code.len(), found);
        }
    }

    #[tokio::test]
    async fn the_tasks_of_a_plan_that_are_to_do_are_prepared() {
        let (graph, builder) = a_builder();
        let to_do = test_task();
        let (_, plan) = a_task_of(&graph, to_do.clone()).await;
        let mut done = test_task();
        done.status = TaskStatus::Completed;
        graph.create_task(plan, &done).await.unwrap();
        let prepared = builder.enrich_plan(plan).await.unwrap();
        let told = (
            prepared.total_tasks,
            prepared.already_done,
            prepared.enriched,
        );
        assert_eq!(told, (2, 1, 1), "{:?}", prepared.errors);
        assert_eq!(prepared.results[0].task_id, to_do.id);
        let kept = graph.get_task(done.id).await.unwrap().unwrap();
        assert_eq!(kept.prompt_cache, None);
        // A plan without a task is not an error.
        let empty = builder.enrich_plan(Uuid::new_v4()).await.unwrap();
        assert_eq!((empty.total_tasks, empty.failed), (0, 0));
    }

    #[test]
    fn a_path_is_told_from_the_nearest_directory() {
        let its = ["/code/app".to_string(), "/code/app/front".to_string()];
        let told = |path: &'static str| from_its_directory(path, &its);
        assert_eq!(told("/code/app/src/lib.rs"), "src/lib.rs");
        assert_eq!(told("/code/app/front/src/App.tsx"), "src/App.tsx");
        assert_eq!(told("/code/appendix/a.rs"), "/code/appendix/a.rs");
        assert_eq!(told("src/lib.rs"), "src/lib.rs");
    }

    #[test]
    fn a_file_that_says_nothing_is_told_by_its_signatures() {
        let mut file = code_doc("a.rs", "app", " ");
        file.signatures = vec!["fn a()".into(), "fn b()".into()];
        assert_eq!(snippet(&file), "fn a()\nfn b()");
        file.docstrings = "What it does".into();
        assert_eq!(snippet(&file), "What it does");
    }

    // -----------------------------------------------------------------
    // Note de-duplication (regression: dedup_by_key only drops neighbours)
    // -----------------------------------------------------------------

    #[test]
    fn non_adjacent_duplicate_notes_are_removed() {
        let a = a_context_note("context", "design ref A", "high", false);
        let b = a_context_note("rfc", "the RFC", "high", false);
        let mut a_again = a.clone();
        a_again.propagated = true;

        // [A, B, A] — both A copies score 1.0, so a stable sort keeps them apart,
        // which is exactly the case dedup_by_key missed.
        let mut notes = vec![a.clone(), b.clone(), a_again];
        dedupe_notes_by_id(&mut notes);

        assert_eq!(notes.len(), 2);
        assert_eq!(notes.iter().filter(|n| n.id == a.id).count(), 1);
        assert!(notes.iter().any(|n| n.id == b.id));
    }

    #[test]
    fn dedupe_keeps_the_most_relevant_copy() {
        let mut low = a_context_note("gotcha", "x", "high", false);
        low.relevance_score = 0.2;
        let mut high = low.clone();
        high.relevance_score = 0.9;

        let mut notes = vec![low, high];
        dedupe_notes_by_id(&mut notes);

        assert_eq!(notes.len(), 1);
        assert!((notes[0].relevance_score - 0.9).abs() < f64::EPSILON);
    }

    // -----------------------------------------------------------------
    // Retrieval scoped to the plan's projects (regression: unscoped search
    // pulled code and decisions from every repository on the machine)
    // -----------------------------------------------------------------

    fn code_doc(
        path: &str,
        slug: &str,
        docstrings: &str,
    ) -> crate::meilisearch::indexes::CodeDocument {
        crate::meilisearch::indexes::CodeDocument {
            id: path.to_string(),
            path: path.to_string(),
            language: "rust".into(),
            symbols: vec![],
            docstrings: docstrings.to_string(),
            signatures: vec![],
            imports: vec![],
            project_id: Uuid::new_v4().to_string(),
            project_slug: slug.to_string(),
        }
    }

    #[test]
    fn code_references_are_merged_by_score_and_path() {
        let refs = vec![
            CodeReference {
                path: "a.rs".into(),
                snippet: "".into(),
                relevance: 0.4,
            },
            CodeReference {
                path: "b.rs".into(),
                snippet: "".into(),
                relevance: 0.9,
            },
            CodeReference {
                path: "a.rs".into(),
                snippet: "".into(),
                relevance: 0.7,
            },
            CodeReference {
                path: "c.rs".into(),
                snippet: "".into(),
                relevance: 0.1,
            },
        ];
        let merged = merge_code_references(refs, 2);

        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].path, "b.rs");
        assert_eq!(merged[1].path, "a.rs");
        assert!(
            (merged[1].relevance - 0.7).abs() < f32::EPSILON,
            "best copy kept"
        );
    }

    #[test]
    fn decisions_are_interleaved_so_every_project_gets_slots() {
        let mk = |d: &str| DecisionNode {
            id: Uuid::new_v4(),
            description: d.into(),
            rationale: String::new(),
            alternatives: vec![],
            chosen_option: None,
            decided_by: "agent".into(),
            decided_at: chrono::Utc::now(),
            status: DecisionStatus::Accepted,
            embedding: None,
            embedding_model: None,
            scar_intensity: 0.0,
            sharing_consent: Default::default(),
        };
        let front = vec![mk("f1"), mk("f2"), mk("f3")];
        let back = vec![mk("b1"), mk("b2")];

        let out = interleave_decisions(vec![front, back], 3);
        let names: Vec<_> = out.iter().map(|d| d.description.as_str()).collect();
        assert_eq!(names, vec!["f1", "b1", "f2"]);
    }

    #[tokio::test]
    async fn similar_code_only_comes_from_the_plans_projects() {
        let builder = a_builder().1;
        builder
            .meili
            .index_code(&code_doc(
                "front/card.tsx",
                "frontend",
                "attention card render",
            ))
            .await
            .unwrap();
        builder
            .meili
            .index_code(&code_doc(
                "obrain/solver.rs",
                "obrain",
                "attention card render",
            ))
            .await
            .unwrap();

        let hits = builder
            .search_similar_code("attention card", 5, &["frontend".to_string()])
            .await
            .unwrap();

        assert!(!hits.is_empty());
        assert!(
            hits.iter().all(|h| h.path.starts_with("front/")),
            "code from another project leaked into the task context: {:?}",
            hits.iter().map(|h| &h.path).collect::<Vec<_>>()
        );
    }

    #[tokio::test]
    async fn a_plan_without_project_gets_no_retrieval_rather_than_everything() {
        let builder = a_builder().1;
        builder
            .meili
            .index_code(&code_doc(
                "obrain/solver.rs",
                "obrain",
                "attention card render",
            ))
            .await
            .unwrap();

        let hits = builder
            .search_similar_code("attention card", 5, &[])
            .await
            .unwrap();
        assert!(hits.is_empty());
    }

    #[tokio::test]
    async fn plan_projects_include_linked_projects_not_only_the_primary() {
        // link_plan_to_project overwrites plan.project_id with the LAST project
        // linked; the membership is the HAS_PLAN edges. A backend task on a
        // frontend+backend plan must still search the backend.
        let graph = crate::neo4j::mock::MockGraphStore::new();
        let mk_project = |slug: &str| ProjectNode {
            id: Uuid::new_v4(),
            name: slug.into(),
            slug: slug.into(),
            root_path: String::new(),
            description: None,
            created_at: chrono::Utc::now(),
            last_synced: None,
            analytics_computed_at: None,
            last_co_change_computed_at: None,
            default_note_energy: None,
            scaffolding_override: None,
            sharing_policy: None,
            watch_enabled: true,
            profile: Default::default(),
        };
        let front = mk_project("frontend");
        graph.create_project(&front).await.unwrap();

        let plan = PlanNode {
            id: Uuid::new_v4(),
            title: "p".into(),
            description: String::new(),
            status: PlanStatus::Draft,
            created_at: chrono::Utc::now(),
            created_by: "test".into(),
            priority: 1,
            project_id: None,
            execution_context: None,
            persona: None,
        };
        graph.create_plan(&plan).await.unwrap();
        graph.link_plan_to_project(plan.id, front.id).await.unwrap();

        let slugs = graph.list_plan_project_slugs(plan.id).await.unwrap();
        assert_eq!(slugs, vec!["frontend".to_string()]);

        let unknown = graph.list_plan_project_slugs(Uuid::new_v4()).await.unwrap();
        assert!(unknown.is_empty());
    }
}
