//! What a workspace is made of when it runs: its services, its stores, its libraries, and which one needs which.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Topology {
    pub components: Vec<PlacedComponent>,
}

/// A component, the project that holds its code, and what it needs.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct PlacedComponent {
    pub component: ComponentSeen,
    pub project_name: Option<String>,
    pub dependencies: Vec<Needs>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ComponentSeen {
    pub id: Uuid,
    pub name: String,
    pub component_type: ComponentKind,
    pub description: Option<String>,
    pub runtime: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub config: Value,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Needs {
    pub to_id: Uuid,
    pub protocol: Option<String>,
    /// Without what it needs, it does not work. Otherwise it goes on, with less.
    pub required: bool,
}

/// The server says it as `MessageQueue`, and reads `message_queue`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentKind {
    #[serde(alias = "Frontend")]
    Frontend,
    #[serde(alias = "Cli")]
    Cli,
    #[serde(alias = "Gateway")]
    Gateway,
    #[serde(alias = "Service")]
    Service,
    #[serde(alias = "Worker")]
    Worker,
    #[serde(alias = "MessageQueue")]
    MessageQueue,
    #[serde(alias = "Cache")]
    Cache,
    #[serde(alias = "Library")]
    Library,
    #[serde(alias = "Database")]
    Database,
    #[serde(alias = "External")]
    External,
    /// One that these screens do not know is one of these too.
    #[serde(other)]
    Other,
}

impl ComponentKind {
    pub const ALL: [Self; 11] = [
        Self::Frontend,
        Self::Cli,
        Self::Gateway,
        Self::Service,
        Self::Worker,
        Self::MessageQueue,
        Self::Cache,
        Self::Library,
        Self::Database,
        Self::External,
        Self::Other,
    ];

    /// As the server reads it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Frontend => "frontend",
            Self::Cli => "cli",
            Self::Gateway => "gateway",
            Self::Service => "service",
            Self::Worker => "worker",
            Self::MessageQueue => "message_queue",
            Self::Cache => "cache",
            Self::Library => "library",
            Self::Database => "database",
            Self::External => "external",
            Self::Other => "other",
        }
    }
}

/// Where in the sources a component was read. None: somebody wrote it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ReadIn {
    /// From the directory of its project.
    pub file: String,
    /// 0: it is not known.
    #[serde(default)]
    pub line: u32,
    /// The package, or the service, that says it.
    #[serde(default)]
    pub package: String,
}

impl ComponentSeen {
    pub fn read_in(&self) -> Option<ReadIn> {
        let said = self.config.get("derived_from")?;
        serde_json::from_value(said.clone()).ok()
    }
}

/// What one writes of a component.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WrittenComponent {
    pub name: String,
    pub component_type: ComponentKind,
    pub description: String,
    pub runtime: String,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NewNeed {
    pub depends_on_id: Uuid,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub protocol: Option<String>,
    pub required: bool,
}

/// The project that holds the code of a component.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HeldBy {
    pub project_id: Uuid,
}

/// What the server read again in the sources.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct ReadAgain {
    pub components_written: usize,
    pub edges_written: usize,
    /// Those whose directory is not there.
    pub projects_skipped: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kind_is_read_as_the_server_says_it_and_as_it_reads_it() {
        for kind in ComponentKind::ALL {
            let name = serde_json::to_value(kind).unwrap();
            assert_eq!(name, kind.name());
            let said = Value::from(format!("{kind:?}"));
            for says in [name, said] {
                assert_eq!(serde_json::from_value::<ComponentKind>(says).unwrap(), kind);
            }
        }
        let new = serde_json::from_value::<ComponentKind>("Satellite".into());
        assert_eq!(new.unwrap(), ComponentKind::Other);
    }
}
