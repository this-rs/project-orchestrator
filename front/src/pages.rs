//! The screens that came.

mod activity;
mod agenda;
mod catalog;
pub mod conversations;
mod decision;
mod decisions;
mod documents;
mod elsewhere;
mod features;
mod intelligence;
mod note;
mod notes;
mod objective;
mod objectives;
mod one;
mod operations;
mod parts;
mod personas;
mod plan;
mod plans;
mod project;
mod projects;
mod proposal;
mod proposals;
mod protocols;
mod relations;
mod session_actions;
mod settings;
mod sharing;
mod sign_in;
mod skill;
mod skills;
mod task;
mod tasks;
mod triggers;
mod vault;
mod workspace_assets;
mod workspaces;

pub use activity::{Activity, Conversation};
pub use agenda::Today;
pub use catalog::{
    FeatureGraph, FeatureGraphs, Persona, Personas, Protocol, Protocols, Skill, Skills,
};
pub use decision::Decision;
pub use decisions::Decisions;
pub use documents::Documents;
pub use elsewhere::Elsewhere;
pub use features::Features as ManageFeatures;
pub use intelligence::{Graph, Intelligence, Vectors};
pub use note::Note;
pub use notes::Notes;
pub use objective::{ObjectiveOfProject, ObjectiveOfWorkspace};
pub use objectives::Objectives;
pub use operations::{
    Admin, Architecture, Automation, Code, Deployments, McpFederation, NeuralRouting, Runner,
    Sharing, Trajectory, Triggers,
};
pub use personas::Personas as ManagePersonas;
pub use plan::Plan;
pub use plans::Plans;
pub use project::Project;
pub use projects::Projects;
pub use proposal::Proposal;
pub use proposals::Proposals;
pub use protocols::Protocols as ManageProtocols;
pub(crate) use session_actions::Actions as SessionActions;
pub use settings::{Providers, Settings};
pub use sign_in::SignIn;
pub use skill::Skill as ExploreSkill;
pub use skills::{ManageSkills, Skills as ExploreSkills};
pub use task::Task;
pub use tasks::Tasks;
pub use triggers::Triggers as ManageTriggers;
pub use vault::Vault;
pub use workspace_assets::WorkspaceAssets;
pub use workspaces::{Overview, WorkspaceSettings, Workspaces};
