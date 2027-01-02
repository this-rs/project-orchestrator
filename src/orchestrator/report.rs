//! What an agent says when its task is over.

use std::path::Path;
use std::slice::from_ref;

use anyhow::Result;
use serde_json::json;
use uuid::Uuid;

use super::context::directories;
use super::runner::{normalize_path, Orchestrator};
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::models::{ProjectNode, TaskNode, TaskStatus};
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::plan::models::UpdateTaskRequest;

impl Orchestrator {
    /// An agent says that its task is over: whether it went well, in words, and the files that it changed. The names of
    /// files that say nothing are given back.
    pub async fn a_task_is_over(
        &self,
        task: &TaskNode,
        went_well: bool,
        summary: &str,
        files: &[String],
    ) -> Result<Vec<String>> {
        let unknown = self.keep_what_it_changed(task.id, files).await?;
        let status = match went_well {
            true => TaskStatus::Completed,
            false => TaskStatus::Failed,
        };
        // What watches a status looks for both.
        let from_to = json!({
            "old_status": task.status.to_string(), "new_status": status.to_string(), "summary": summary,
        });
        let change = UpdateTaskRequest {
            status: Some(status),
            ..Default::default()
        };
        let plans = self.plan_manager();
        let updated = plans.update_task(task.id, change).await?;
        let (kind, action) = (EntityType::Task, CrudAction::StatusChanged);
        let turned = CrudEvent::new(kind, action, task.id.to_string()).with_payload(from_to);
        plans.tell([updated, turned]);
        Ok(unknown)
    }

    /// The files that a task has changed are read again, for the project that they are in, then linked to it: one that was
    /// just made is in the graph by then.
    async fn keep_what_it_changed(&self, task: Uuid, names: &[String]) -> Result<Vec<String>> {
        if names.is_empty() {
            return Ok(Vec::new());
        }
        let projects = match self.neo4j().get_plan_id_for_task(task).await? {
            Some(plan) => self.context_builder().projects_of(plan).await?,
            None => Vec::new(),
        };
        for name in names {
            let Some((project, file)) = place(name, &projects) else {
                continue;
            };
            let (file, id) = (Path::new(&file), Some(project.id));
            let read = self.sync_file_for_project(file, id, Some(&project.slug));
            if let Err(error) = read.await {
                let file = file.display();
                tracing::warn!(%task, %file, %error, "A file that a task changed could not be read");
            }
        }
        let files = self.context_builder().files_named(names, &projects).await?;
        let (known, unknown): (Vec<_>, Vec<_>) = files.into_iter().partition(|f| f.known.is_some());
        let known: Vec<_> = known.into_iter().map(|file| file.path).collect();
        self.plan_manager().link_task_to_files(task, &known).await?;
        Ok(unknown.into_iter().map(|file| file.path).collect())
    }
}

/// Where this file is, and in which of these projects: a name is from the directory of the first project that has it, or a
/// whole path.
fn place<'a>(name: &str, projects: &'a [ProjectNode]) -> Option<(&'a ProjectNode, String)> {
    let name = Path::new(name.trim());
    let mut places = projects.iter().filter_map(|project| {
        let directory = directories(from_ref(project)).pop()?;
        let file = Path::new(&directory).join(name);
        let file = normalize_path(&file.to_string_lossy());
        let is_there = Path::new(&file).starts_with(&directory) && Path::new(&file).is_file();
        is_there.then_some((project, file))
    });
    match name.is_absolute() {
        // One project can be inside another.
        true => places.max_by_key(|(project, _)| project.root_path.len()),
        false => places.next(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::test_project_named;

    #[test]
    fn a_file_is_looked_for_in_the_projects_and_nowhere_else() {
        let dir = tempfile::tempdir().unwrap();
        let root = normalize_path(&dir.path().to_string_lossy());
        for file in ["whole/a.rs", "whole/part/a.rs", "outside.rs"] {
            let path = dir.path().join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        let project = |name: &str, at: &str| ProjectNode {
            root_path: format!("{root}/{at}"),
            ..test_project_named(name)
        };
        let projects = [project("whole", "whole"), project("part", "whole/part")];
        let found = |name: &str| {
            let found = place(name, &projects);
            found.map(|(project, file)| (project.slug.clone(), file))
        };
        let at = |slug: &str, file: &str| Some((slug.to_string(), format!("{root}/{file}")));
        assert_eq!(found("part/a.rs"), at("whole", "whole/part/a.rs"));
        assert_eq!(found("./a.rs"), at("whole", "whole/a.rs"));
        let whole = format!("{root}/whole/part/a.rs");
        assert_eq!(found(&whole), at("part", "whole/part/a.rs"));
        for name in ["../outside.rs", "b.rs", "", &format!("{root}/outside.rs")] {
            assert_eq!(found(name), None, "{name}");
        }
    }
}
