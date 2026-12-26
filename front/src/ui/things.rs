//! What the things that a page speaks of are called, and drawn as, from their kind on the wire.

use icondata_core::Icon;
use icondata_lu as lu;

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
        _ => wire.replace('_', " "),
    }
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
        "chat_session" => lu::LuMessageSquare,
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
        assert_eq!(kind_of("chat_session"), "chat session");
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
