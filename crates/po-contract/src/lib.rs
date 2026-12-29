//! What the server and the screens of Project Orchestrator say to each other.
//!
//! One definition, compiled into both: the server answers with these types, and the screens (`front/`, in WebAssembly)
//! read them. A field that is renamed here, or that is no longer there, stops the screens from compiling. The TypeScript
//! front end declares its own copies by hand, and finds out in front of somebody.
//!
//! A type comes here with the first screen that reads it. The server keeps its old path to it (`pub use`), so that nothing
//! else moves.

pub mod accounts;
pub mod activity;
pub mod attention;
pub mod catalog;
pub mod code;
pub mod components;
pub mod consent;
pub mod conversations;
pub mod dates;
pub mod decisions;
pub mod deployments;
pub mod documents;
pub mod engines;
pub mod events;
pub mod features;
pub mod feedback;
pub mod figures;
pub mod intelligence;
pub mod notes;
pub mod objectives;
pub mod operations;
pub mod personas;
pub mod plan_runs;
pub mod plans;
pub mod projects;
pub mod protocols;
pub mod providers;
pub mod rfcs;
pub mod routing;
pub mod scenes;
pub mod server;
pub mod settings;
pub mod skills;
pub mod tasks;
pub mod tool_servers;
pub mod triggers;
pub mod vault;
pub mod workspaces;

/// Distinguishes "field absent" from "field set to null".
///
/// `Option<T>` alone conflates the two: `{}` and `{"project_id": null}` both
/// give `None`. Re-scoping needs them apart — absent means "leave the scope
/// alone", null means "make it transverse". Declared as `Option<Option<T>>`
/// with `#[serde(default, deserialize_with = "double_option")]`.
pub fn double_option<'de, D, T>(deserializer: D) -> Result<Option<Option<T>>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    serde::Deserialize::deserialize(deserializer).map(Some)
}
