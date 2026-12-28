//! The screens that came.

mod activity;
mod agenda;
mod catalog;
pub mod conversations;
mod decision;
mod decisions;
mod documents;
mod elsewhere;
mod intelligence;
mod note;
mod notes;
mod objective;
mod objectives;
mod one;
mod operations;
mod parts;
mod persona;
mod personas;
mod plan;
mod plans;
mod project;
mod projects;
mod proposal;
mod proposals;
mod relations;
mod settings;
mod sign_in;
mod skill;
mod skills;
mod task;
mod tasks;
mod vault;
mod workspaces;

pub use activity::{Activity, Conversation};
pub use agenda::Today;
pub use catalog::{FeatureGraph, FeatureGraphs, Protocol, Protocols};
pub use decision::Decision;
pub use decisions::Decisions;
pub use documents::Documents;
pub use elsewhere::Elsewhere;
pub use intelligence::{Graph, Intelligence, Vectors};
pub use note::Note;
pub use notes::Notes;
pub use objective::{ObjectiveOfProject, ObjectiveOfWorkspace};
pub use objectives::Objectives;
pub use operations::{
    Admin, Architecture, Automation, Code, Deployments, McpFederation, NeuralRouting, Runner,
    Sharing, Trajectory, Triggers,
};
pub use persona::Persona;
pub use personas::Personas;
pub use plan::Plan;
pub use plans::Plans;
pub use project::Project;
pub use projects::Projects;
pub use proposal::Proposal;
pub use proposals::Proposals;
pub use settings::{Providers, Settings};
pub use sign_in::SignIn;
pub use skill::Skill;
pub use skills::Skills;
pub use task::Task;
pub use tasks::Tasks;
pub use vault::Vault;
pub use workspaces::{Overview, Workspaces};
