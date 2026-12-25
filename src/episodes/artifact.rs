//! What a project can give to another of what it lived: its episodes without what names it, and the files that change
//! together, named from its own directory.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use super::PortableEpisode;
use crate::neo4j::models::{CoChangePair, ProjectNode};
use crate::orchestrator::context::directories;
use crate::plan::models::from_its_directory;

/// Two parts of the code that go together.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactEdge {
    pub source: String,
    pub target: String,
    pub relation: String,
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrichedArtifact {
    pub schema_version: u32,
    pub exported_at: DateTime<Utc>,
    /// The slug of the project.
    pub source_project: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub structure: Vec<ArtifactEdge>,
    pub episodes: Vec<PortableEpisode>,
    pub stats: ArtifactStats,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactStats {
    pub edge_count: usize,
    pub episode_count: usize,
    pub episodes_with_lessons: usize,
    pub total_notes_produced: usize,
    pub total_decisions_made: usize,
}

impl EnrichedArtifact {
    pub fn of(
        project: &ProjectNode,
        episodes: Vec<PortableEpisode>,
        together: Vec<CoChangePair>,
    ) -> Self {
        // Whoever receives it has the code elsewhere, if at all.
        let its = directories(std::slice::from_ref(project));
        let named = |path: &str| from_its_directory(path, &its).to_string();
        let edges = together.iter().map(|pair| ArtifactEdge {
            source: named(&pair.file_a),
            target: named(&pair.file_b),
            relation: "CO_CHANGED".to_string(),
            weight: pair.count as f64,
        });
        let structure: Vec<_> = edges.collect();
        let stats = ArtifactStats {
            edge_count: structure.len(),
            episode_count: episodes.len(),
            episodes_with_lessons: episodes.iter().filter(|it| it.lesson.is_some()).count(),
            total_notes_produced: episodes.iter().map(|it| it.outcome.notes_produced).sum(),
            total_decisions_made: episodes.iter().map(|it| it.outcome.decisions_made).sum(),
        };
        Self {
            schema_version: 1,
            exported_at: Utc::now(),
            source_project: project.slug.clone(),
            structure,
            episodes,
            stats,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::test_project_named;

    #[test]
    fn the_files_that_go_together_are_named_from_the_project() {
        let project = ProjectNode {
            root_path: "/home/ada/lived/".into(),
            ..test_project_named("Lived")
        };
        let pair = CoChangePair {
            file_a: "/home/ada/lived/src/lock.rs".into(),
            file_b: "/home/ada/lived/src/gate.rs".into(),
            count: 3,
            last_at: None,
        };
        let given = EnrichedArtifact::of(&project, vec![], vec![pair]);
        let edge = &given.structure[0];
        let names = (edge.source.as_str(), edge.target.as_str(), edge.weight);
        assert_eq!(names, ("src/lock.rs", "src/gate.rs", 3.0));
        assert_eq!((given.stats.edge_count, given.stats.episode_count), (1, 0));
        assert!(!serde_json::to_string(&given).unwrap().contains("ada"));
    }
}
