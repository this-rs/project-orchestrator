//! Index definitions for Meilisearch
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::client::MeiliClient;
use crate::neo4j::models::{DecisionNode, FunctionNode, ProjectNode};
use crate::notes::{Note, NoteAnchor, NoteScope};

/// Search result with ranking score
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit<T> {
    pub document: T,
    /// Ranking score from Meilisearch (0.0 to 1.0, higher is better)
    pub score: f64,
}

/// Code document for indexing
///
/// Lightweight document for semantic search - does NOT store full file content.
/// Use Neo4j for structural queries, file system for actual code.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeDocument {
    pub id: String,
    pub path: String,
    pub language: String,
    /// Symbol names (functions, structs, traits, enums)
    pub symbols: Vec<String>,
    /// Concatenated docstrings for semantic search
    pub docstrings: String,
    /// Function signatures for quick reference (e.g., "fn new(url: &str) -> Result<Self>")
    pub signatures: Vec<String>,
    /// Import paths
    pub imports: Vec<String>,
    /// Project ID (required for multi-project support)
    pub project_id: String,
    /// Project slug (required for filtering)
    pub project_slug: String,
}

/// Decision document for indexing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionDocument {
    pub id: String,
    pub description: String,
    pub rationale: String,
    /// The task the decision belongs to, if any. `None` for a decision taken
    /// outside any plan: an empty string would be a task id that names nothing,
    /// and would look like a real one to every filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    pub agent: String,
    pub timestamp: String,
    pub tags: Vec<String>,
    #[serde(default)]
    pub project_id: Option<String>,
    #[serde(default)]
    pub project_slug: Option<String>,
}

/// Knowledge Note document for indexing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoteDocument {
    /// Unique identifier (UUID)
    pub id: String,
    /// Project ID (UUID)
    pub project_id: String,
    /// Project slug for filtering
    pub project_slug: String,
    /// Type of note (guideline, gotcha, pattern, context, tip, observation, assertion)
    pub note_type: String,
    /// Status (active, needs_review, stale, obsolete, archived)
    pub status: String,
    /// Importance level (low, medium, high, critical)
    pub importance: String,
    /// Scope type (project, module, file, function, struct, trait)
    pub scope_type: String,
    /// Scope path (e.g., "src/auth/jwt.rs::validate_token")
    pub scope_path: String,
    /// The full content/text of the note (main searchable field)
    pub content: String,
    /// Tags for categorization and search
    pub tags: Vec<String>,
    /// Entity identifiers this note is attached to
    pub anchor_entities: Vec<String>,
    /// Unix timestamp for creation
    pub created_at: i64,
    /// Who created the note
    pub created_by: String,
    /// Staleness score (0.0 - 1.0)
    pub staleness_score: f64,
    /// Who wrote the note (`human` | `agent` | `system`), from `Note::author_kind`.
    ///
    /// Empty on a document indexed before the provenance change: `notes::visibility`
    /// then falls back to the `auto-observed` tag, which every detector note has
    /// carried since it existed.
    #[serde(default)]
    pub author_kind: String,
    /// Whether a person has vouched for this note (`Note::is_human_confirmed`).
    #[serde(default)]
    pub human_confirmed: bool,
    /// The note's memory horizon (`ephemeral` | `operational` | `consolidated`).
    #[serde(default)]
    pub memory_horizon: String,
}

/// What is searched of a file, but for the project that it is of.
pub struct SearchedFile<'a> {
    pub path: &'a str,
    pub language: &'a str,
    pub symbols: Vec<SearchedSymbol<'a>>,
    /// What it names besides, and that the graph does not keep.
    pub others: Vec<String>,
    /// Each with its line.
    pub imports: Vec<(u32, String)>,
}

/// A function, a struct, a trait or an enum. In a document they are in the order of their lines.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub struct SearchedSymbol<'a> {
    pub line: u32,
    pub name: &'a str,
    /// That of a function.
    pub signature: Option<String>,
    pub docstring: Option<&'a str>,
}

impl<'a> SearchedSymbol<'a> {
    pub fn function(function: &'a FunctionNode) -> Self {
        Self {
            line: function.line_start,
            name: &function.name,
            signature: Some(function.signature()),
            docstring: function.docstring.as_deref(),
        }
    }

    /// A struct, a trait or an enum.
    pub fn of_type(line: u32, name: &'a str, docstring: Option<&'a str>) -> Self {
        Self {
            line,
            name,
            signature: None,
            docstring,
        }
    }
}

impl CodeDocument {
    pub fn of(mut file: SearchedFile<'_>, project_id: &str, project_slug: &str) -> Self {
        file.symbols.sort_unstable();
        file.imports.sort_unstable();
        let symbols = file.symbols.iter().map(|s| s.name.to_string());
        let docstrings = file.symbols.iter().filter_map(|s| s.docstring);
        let docstrings = docstrings.collect::<Vec<_>>().join("\n\n");
        Self {
            id: MeiliClient::path_to_id(file.path),
            path: file.path.to_string(),
            language: file.language.to_string(),
            symbols: symbols.chain(file.others).collect(),
            docstrings,
            signatures: file
                .symbols
                .into_iter()
                .filter_map(|s| s.signature)
                .collect(),
            imports: file.imports.into_iter().map(|(_, path)| path).collect(),
            project_id: project_id.to_string(),
            project_slug: project_slug.to_string(),
        }
    }
}

impl DecisionDocument {
    /// What is searched of a decision, with the task that recorded it and the project that it is of.
    pub fn of(decision: &DecisionNode, task: Option<Uuid>, project: Option<&ProjectNode>) -> Self {
        Self {
            id: decision.id.to_string(),
            description: decision.description.clone(),
            rationale: decision.rationale.clone(),
            task_id: task.map(|t| t.to_string()),
            agent: decision.decided_by.clone(),
            timestamp: decision.decided_at.to_rfc3339(),
            tags: vec![],
            project_id: project.map(|p| p.id.to_string()),
            project_slug: project.map(|p| p.slug.clone()),
        }
    }
}

impl NoteDocument {
    /// What is searched of a note, with the slug of its project (`""` when it has none) and what it is
    /// anchored to.
    pub fn of(note: &Note, project_slug: String, anchors: &[NoteAnchor]) -> Self {
        let (scope_type, scope_path) = match &note.scope {
            NoteScope::Workspace => ("workspace", ""),
            NoteScope::Project => ("project", ""),
            NoteScope::Module(path) => ("module", path.as_str()),
            NoteScope::File(path) => ("file", path.as_str()),
            NoteScope::Function(name) => ("function", name.as_str()),
            NoteScope::Struct(name) => ("struct", name.as_str()),
            NoteScope::Trait(name) => ("trait", name.as_str()),
        };
        let anchors = anchors.iter();
        Self {
            id: note.id.to_string(),
            project_id: note.project_id.map(|id| id.to_string()).unwrap_or_default(),
            project_slug,
            note_type: note.note_type.to_string(),
            status: note.status.to_string(),
            importance: note.importance.to_string(),
            scope_type: scope_type.to_string(),
            scope_path: scope_path.to_string(),
            content: note.content.clone(),
            tags: note.tags.clone(),
            anchor_entities: anchors
                .map(|a| format!("{}:{}", a.entity_type, a.entity_id))
                .collect(),
            created_at: note.created_at.timestamp(),
            created_by: note.created_by.clone(),
            staleness_score: note.staleness_score,
            author_kind: note.author_kind.as_str().to_string(),
            human_confirmed: note.is_human_confirmed(),
            memory_horizon: note.memory_horizon.to_string(),
        }
    }
}

/// Statistics for a Meilisearch index
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexStats {
    pub total_documents: usize,
    pub is_indexing: bool,
}

/// Index names
pub mod index_names {
    pub const CODE: &str = "code";
    pub const DECISIONS: &str = "decisions";
    pub const NOTES: &str = "notes";
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::neo4j::traits::*;

    #[test]
    fn a_document_tells_a_file_in_the_order_of_its_lines() {
        let file = SearchedFile {
            path: "src/lib.rs",
            language: "rust",
            symbols: vec![
                SearchedSymbol::of_type(9, "Late", Some("last")),
                SearchedSymbol::of_type(2, "Early", Some("first")),
            ],
            others: vec!["aside".into()],
            imports: vec![(4, "b".into()), (4, "a".into()), (1, "c".into())],
        };
        let document = CodeDocument::of(file, "p", "slug");
        assert_eq!(document.symbols, ["Early", "Late", "aside"]);
        assert_eq!(document.docstrings, "first\n\nlast");
        assert_eq!(document.imports, ["c", "a", "b"]);
    }

    #[test]
    fn test_code_document_serialization() {
        let doc = CodeDocument {
            id: "abc123".to_string(),
            path: "src/main.rs".to_string(),
            language: "rust".to_string(),
            symbols: vec!["main".to_string(), "Config".to_string()],
            docstrings: "Main entry point".to_string(),
            signatures: vec!["fn main()".to_string()],
            imports: vec!["std::io".to_string()],
            project_id: "proj-1".to_string(),
            project_slug: "my-project".to_string(),
        };

        let json = serde_json::to_string(&doc).unwrap();
        let deserialized: CodeDocument = serde_json::from_str(&json).unwrap();

        assert_eq!(doc.id, deserialized.id);
        assert_eq!(doc.path, deserialized.path);
        assert_eq!(doc.symbols, deserialized.symbols);
        assert_eq!(doc.project_slug, deserialized.project_slug);
    }

    #[test]
    fn test_decision_document_serialization() {
        let doc = DecisionDocument {
            id: "dec-1".to_string(),
            description: "Use async/await".to_string(),
            rationale: "Better performance".to_string(),
            task_id: Some("task-1".to_string()),
            agent: "claude".to_string(),
            timestamp: "2024-01-01T00:00:00Z".to_string(),
            tags: vec!["architecture".to_string()],
            project_id: Some("proj-1".to_string()),
            project_slug: Some("my-project".to_string()),
        };

        let json = serde_json::to_string(&doc).unwrap();
        let deserialized: DecisionDocument = serde_json::from_str(&json).unwrap();

        assert_eq!(doc.id, deserialized.id);
        assert_eq!(doc.description, deserialized.description);
        assert_eq!(doc.project_id, deserialized.project_id);
    }

    #[test]
    fn test_decision_document_without_project() {
        // Test that project_id and project_slug default to None
        let json = r#"{
            "id": "dec-1",
            "description": "Test",
            "rationale": "Test reason",
            "task_id": "task-1",
            "agent": "test",
            "timestamp": "2024-01-01",
            "tags": []
        }"#;

        let doc: DecisionDocument = serde_json::from_str(json).unwrap();
        assert!(doc.project_id.is_none());
        assert!(doc.project_slug.is_none());
    }

    #[test]
    fn test_note_document_serialization() {
        let doc = NoteDocument {
            id: "note-1".to_string(),
            project_id: "proj-1".to_string(),
            project_slug: "my-project".to_string(),
            note_type: "guideline".to_string(),
            status: "active".to_string(),
            importance: "high".to_string(),
            scope_type: "file".to_string(),
            scope_path: "src/main.rs".to_string(),
            content: "Always handle errors properly".to_string(),
            tags: vec!["error-handling".to_string()],
            anchor_entities: vec!["file:src/main.rs".to_string()],
            created_at: 1704067200,
            created_by: "claude".to_string(),
            staleness_score: 0.0,
            author_kind: "agent".to_string(),
            human_confirmed: false,
            memory_horizon: "operational".to_string(),
        };

        let json = serde_json::to_string(&doc).unwrap();
        let deserialized: NoteDocument = serde_json::from_str(&json).unwrap();

        assert_eq!(doc.id, deserialized.id);
        assert_eq!(doc.note_type, deserialized.note_type);
        assert_eq!(doc.content, deserialized.content);
        assert_eq!(doc.staleness_score, deserialized.staleness_score);
    }

    #[test]
    fn test_search_hit_serialization() {
        let hit = SearchHit {
            document: CodeDocument {
                id: "test".to_string(),
                path: "test.rs".to_string(),
                language: "rust".to_string(),
                symbols: vec![],
                docstrings: "".to_string(),
                signatures: vec![],
                imports: vec![],
                project_id: "".to_string(),
                project_slug: "".to_string(),
            },
            score: 0.85,
        };

        let json = serde_json::to_string(&hit).unwrap();
        let deserialized: SearchHit<CodeDocument> = serde_json::from_str(&json).unwrap();

        assert_eq!(hit.score, deserialized.score);
        assert_eq!(hit.document.id, deserialized.document.id);
    }

    #[test]
    fn test_index_stats_serialization() {
        let stats = IndexStats {
            total_documents: 1000,
            is_indexing: false,
        };

        let json = serde_json::to_string(&stats).unwrap();
        let deserialized: IndexStats = serde_json::from_str(&json).unwrap();

        assert_eq!(stats.total_documents, deserialized.total_documents);
        assert_eq!(stats.is_indexing, deserialized.is_indexing);
    }
}
