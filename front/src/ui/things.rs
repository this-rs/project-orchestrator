//! What the things that a page speaks of are called, and drawn as, from their kind on the wire.

use icondata_core::Icon;
use icondata_lu as lu;

use super::words;
use crate::tr;

/// `File`, `file`, `feature_graph`: some answers write them as the graph does. One that has no name here is shown as it is.
pub fn kind_of(wire: &str) -> String {
    match wire.to_ascii_lowercase().as_str() {
        "file" => tr!("forms.entityType.file"),
        "function" => tr!("forms.entityType.function"),
        "struct" => tr!("forms.entityType.struct"),
        "trait" => tr!("forms.entityType.trait"),
        "module" => tr!("forms.entityType.module"),
        "task" => tr!("forms.entityType.task"),
        "plan" => tr!("forms.entityType.plan"),
        "decision" => tr!("forms.entityType.decision"),
        "skill" => tr!("forms.entityType.skill"),
        "protocol" => tr!("forms.entityType.protocol"),
        "feature_graph" | "featuregraph" => tr!("forms.entityType.feature_graph"),
        "note" => tr!("nomenclature.notes.singular"),
        "rfc" => tr!("nomenclature.proposals.singular"),
        "project" => tr!("nomenclature.projects.singular"),
        "milestone" | "workspace_milestone" => tr!("nomenclature.objectives.singular"),
        "workspace" => tr!("nomenclature.workspaces.singular"),
        "persona" => tr!("nomenclature.personas.singular"),
        "document" => tr!("nomenclature.documents.singular"),
        "trajectory" => tr!("nomenclature.trajectory.singular"),
        "episode" => tr!("glossary.episode.label"),
        "constraint" => tr!("glossary.constraint.label"),
        "component" => tr!("glossary.component.label"),
        "resource" => tr!("intelDashboard.dimension.resource"),
        "step" => tr!("intelPage.graph.legend.step"),
        "release" => tr!("deployments.deployDialog.version"),
        "commit" => tr!("graph.types.commit"),
        "alert" => tr!("front.now.alert"),
        "chat_session" | "conversation" => tr!("graph.types.chat_session"),
        "protocol_run" => tr!("front.triggers.kind.protocolRun"),
        "deployment" => tr!("front.triggers.kind.deployment"),
        _ => wire.replace('_', " "),
    }
}

/// What was done, in a word.
pub fn did(action: &str) -> String {
    match action {
        "created" => tr!("front.now.did.created"),
        "updated" => tr!("front.now.did.updated"),
        "deleted" => tr!("front.now.did.deleted"),
        "linked" => tr!("front.now.did.linked"),
        "unlinked" => tr!("front.now.did.unlinked"),
        "progress" => tr!("activity.lifecycle.progress"),
        "synced" => tr!("front.now.did.synced"),
        "status_changed" => tr!("front.now.did.status"),
        other => words::spelled(other),
    }
}

/// Several of them, over a list. None: there is no word for it but that of the wire.
pub fn kinds_of(wire: &str) -> Option<String> {
    Some(match wire {
        "task" => tr!("nav.concepts.tasks"),
        "plan" => tr!("nav.concepts.plans"),
        "decision" => tr!("nav.concepts.decisions"),
        "note" => tr!("nav.concepts.notes"),
        "project" => tr!("nav.concepts.projects"),
        "milestone" | "workspace_milestone" => tr!("nav.concepts.objectives"),
        "skill" => tr!("nav.concepts.skills"),
        "constraint" => tr!("planDetail.artefacts.constraints"),
        "step" => tr!("taskDetail.steps.title"),
        "commit" => tr!("taskDetail.commits.title"),
        "criterion" => tr!("taskDetail.acceptance"),
        "release" => tr!("projects.detail.releases"),
        "file" => tr!("featureGraphs.typePlurals.file"),
        "function" => tr!("front.ops.functions"),
        "component" => tr!("front.workspace.components"),
        "resource" => tr!("front.workspace.resources"),
        _ => return None,
    })
}

/// The kinds that one can link something to, by hand.
pub const LINKED_TO: [&str; 11] = [
    "file",
    "function",
    "struct",
    "trait",
    "module",
    "task",
    "plan",
    "decision",
    "skill",
    "protocol",
    "feature_graph",
];

pub fn drawing_of(wire: &str) -> Icon {
    match wire.to_ascii_lowercase().as_str() {
        "file" => lu::LuFileCode,
        "function" => lu::LuSquareFunction,
        "struct" | "trait" | "enum" | "impl" => lu::LuBraces,
        "module" | "project" => lu::LuFolder,
        "task" => lu::LuSquareCheck,
        "plan" | "step" => lu::LuClipboardList,
        "commit" => lu::LuGitCommitHorizontal,
        "decision" => lu::LuScale,
        "constraint" => lu::LuShieldCheck,
        "milestone" | "workspace_milestone" => lu::LuFlag,
        "skill" => lu::LuBrain,
        "protocol" => lu::LuWorkflow,
        "feature_graph" | "featuregraph" => lu::LuNetwork,
        "note" => lu::LuFileText,
        "chat_session" | "conversation" => lu::LuMessageSquare,
        "rfc" => lu::LuFilePen,
        "persona" => lu::LuUserRound,
        "release" => lu::LuTag,
        "workspace" => lu::LuLayers,
        "document" => lu::LuFiles,
        _ => lu::LuBox,
    }
}

/// The last part of a path; anything else is its own name.
pub fn short(wire: &str, id: &str) -> String {
    let last = id.rsplit('/').find(|part| !part.is_empty());
    match last {
        Some(name) if wire.eq_ignore_ascii_case("file") => name.to_string(),
        _ => id.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kind_has_a_name_however_it_is_written() {
        assert_eq!(kind_of("File"), "File");
        assert_eq!(kind_of("feature_graph"), kind_of("FeatureGraph"));
        assert_eq!(kind_of("chat_session"), "Conversation");
        assert_eq!(kind_of("graph_layer"), "graph layer");
        for kind in LINKED_TO {
            assert_ne!(kind_of(kind), kind, "{kind}");
        }
    }

    #[test]
    fn a_file_is_called_by_its_name() {
        assert_eq!(short("file", "src/notes/mod.rs"), "mod.rs");
        assert_eq!(short("function", "a::b/c"), "a::b/c");
        assert_eq!(short("file", "/"), "/");
    }
}
