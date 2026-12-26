//! What the server and the screens of Project Orchestrator say to each other.
//!
//! One definition, compiled into both: the server answers with these types, and the screens (`front/`, in WebAssembly)
//! read them. A field that is renamed here, or that is no longer there, stops the screens from compiling. The TypeScript
//! front end declares its own copies by hand, and finds out in front of somebody.
//!
//! A type comes here with the first screen that reads it. The server keeps its old path to it (`pub use`), so that nothing
//! else moves.

pub mod accounts;
pub mod consent;
pub mod conversations;
pub mod dates;
pub mod decisions;
pub mod documents;
pub mod events;
pub mod feedback;
pub mod notes;
pub mod plans;
pub mod rfcs;
pub mod tasks;
pub mod workspaces;
