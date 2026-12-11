//! Conservative compatibility guard for Claude Code custom agent definitions.
//!
//! PO cannot translate an arbitrary `.claude/agents` definition into another
//! provider's session without losing its hooks, MCP configuration, memory,
//! skills, isolation or tool restrictions. Until that translation is supported,
//! retain the native Agent tool when custom definitions may be available.
//!
//! This module inventories file *presence*, never agent names, frontmatter or
//! prompt contents. Callers supply the exact agent directories of the session's
//! already-authorized project/additional-directory/user sources. No HOME is
//! discovered here, no symlink is deliberately followed, and an incomplete
//! inventory means "keep native", not "there are no custom agents".
//!
//! The inventory is an opening-time compatibility hint, not a filesystem sandbox
//! or an atomic snapshot. It grants no access and never changes permissions.

use std::collections::HashSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

/// A closed, value-free reason suitable for a public system notice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativeAgentReason {
    /// Definitions were supplied through the session's `--agents` configuration.
    ExplicitDefinitions,
    /// A Markdown candidate exists; only the native CLI interprets its contents.
    AgentFilesPresent,
    /// A symlink, inaccessible source, invalid root or exhausted bound prevented
    /// proving that the supplied sources contain no custom definition.
    InventoryUncertain,
}

impl NativeAgentReason {
    pub(crate) fn code(self) -> &'static str {
        match self {
            Self::ExplicitDefinitions => "custom_agents_explicit",
            Self::AgentFilesPresent => "custom_agent_files_present",
            Self::InventoryUncertain => "custom_agent_inventory_uncertain",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CustomAgentInventory {
    /// Every supplied source was absent or fully inventoried without a candidate.
    Clear,
    /// The CLI must retain ownership of its custom agent semantics.
    KeepNative(NativeAgentReason),
}

impl CustomAgentInventory {
    pub(crate) fn keeps_native(self) -> bool {
        matches!(self, Self::KeepNative(_))
    }

    pub(crate) fn reason(self) -> Option<NativeAgentReason> {
        match self {
            Self::Clear => None,
            Self::KeepNative(reason) => Some(reason),
        }
    }
}

#[derive(Clone, Copy)]
struct Limits {
    roots: usize,
    entries: usize,
    directories: usize,
    depth: usize,
}

const LIMITS: Limits = Limits {
    roots: 64,
    entries: 1_024,
    directories: 128,
    depth: 8,
};
const MAX_ROOT_BYTES: usize = 8_192;
const MAX_ROOT_COMPONENTS: usize = 128;

/// Inventories only the supplied agent directories (not whole projects).
///
/// Include each `.claude/agents` between the cwd and its authorized project root,
/// the `.claude/agents` of authorized additional directories, and the actual
/// launched session's user source if enabled. Do not substitute a different
/// account's HOME. `explicit_definitions` is true only for non-empty `--agents`.
/// An unknown/unavailable source should be represented by an uncertain result at
/// the caller, never silently omitted from an alleged complete inventory.
pub(crate) fn inspect_custom_agents(
    agent_directories: &[PathBuf],
    explicit_definitions: bool,
) -> CustomAgentInventory {
    inspect_with_limits(agent_directories, explicit_definitions, LIMITS)
}

fn uncertain() -> CustomAgentInventory {
    CustomAgentInventory::KeepNative(NativeAgentReason::InventoryUncertain)
}

/// Rejects known symlink components before any directory enumeration. This is
/// deliberately conservative for alias roots too: their authoritative resolved
/// path belongs to the caller, not to an implicit canonicalization here.
fn root_present_without_links(root: &Path) -> Result<bool, ()> {
    if !root.is_absolute()
        || root.as_os_str().len() > MAX_ROOT_BYTES
        || root.components().count() > MAX_ROOT_COMPONENTS
    {
        return Err(());
    }
    let mut prefix = PathBuf::new();
    for component in root.components() {
        if matches!(component, Component::ParentDir | Component::CurDir) {
            return Err(());
        }
        prefix.push(component.as_os_str());
        let metadata = match fs::symlink_metadata(&prefix) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(_) => return Err(()),
        };
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(());
        }
    }
    Ok(true)
}

fn inspect_with_limits(
    roots: &[PathBuf],
    explicit_definitions: bool,
    limits: Limits,
) -> CustomAgentInventory {
    if explicit_definitions {
        return CustomAgentInventory::KeepNative(NativeAgentReason::ExplicitDefinitions);
    }
    if roots.len() > limits.roots {
        return uncertain();
    }
    let mut pending = Vec::new();
    let mut seen = HashSet::new();
    for root in roots {
        if !seen.insert(root.clone()) {
            continue;
        }
        match root_present_without_links(root) {
            Ok(false) => {}
            Ok(true) => pending.push((root.clone(), 0)),
            Err(()) => return uncertain(),
        }
    }
    let mut entries = 0;
    let mut directories = 0;
    while let Some((directory, depth)) = pending.pop() {
        directories += 1;
        if directories > limits.directories {
            return uncertain();
        }
        let children = match fs::read_dir(&directory) {
            Ok(children) => children,
            Err(_) => return uncertain(),
        };
        for child in children {
            entries += 1;
            if entries > limits.entries {
                return uncertain();
            }
            let child = match child {
                Ok(child) => child,
                Err(_) => return uncertain(),
            };
            let kind = match child.file_type() {
                Ok(kind) => kind,
                Err(_) => return uncertain(),
            };
            if kind.is_symlink() {
                return uncertain();
            }
            let path = child.path();
            if kind.is_file()
                && path
                    .extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("md"))
            {
                return CustomAgentInventory::KeepNative(NativeAgentReason::AgentFilesPresent);
            }
            if kind.is_dir() {
                if depth >= limits.depth {
                    return uncertain();
                }
                pending.push((path, depth + 1));
            } else if !kind.is_file() {
                // A special file is not opened and cannot establish a clear inventory.
                return uncertain();
            }
        }
    }
    CustomAgentInventory::Clear
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        // The fixture owns this path. Resolve the host's /var or /tmp alias so
        // the tests exercise the inventory, not its deliberately conservative
        // rejection of a system symlink in the caller's supplied root.
        let root = dir.path().canonicalize().unwrap().join("agents");
        (dir, root)
    }

    #[test]
    fn absent_and_empty_sources_are_clear() {
        let (_dir, root) = fixture();
        assert_eq!(
            inspect_custom_agents(&[], false),
            CustomAgentInventory::Clear
        );
        assert_eq!(
            inspect_custom_agents(std::slice::from_ref(&root), false),
            CustomAgentInventory::Clear
        );
        fs::create_dir(&root).unwrap();
        assert_eq!(
            inspect_custom_agents(&[root], false),
            CustomAgentInventory::Clear
        );
    }

    #[test]
    fn explicit_definitions_keep_the_native_tool_without_reading_sources() {
        let inventory = inspect_custom_agents(&[PathBuf::from("relative-and-unreadable")], true);
        assert_eq!(
            inventory,
            CustomAgentInventory::KeepNative(NativeAgentReason::ExplicitDefinitions)
        );
        assert!(inventory.keeps_native());
        assert_eq!(inventory.reason().unwrap().code(), "custom_agents_explicit");
    }

    #[test]
    fn nested_markdown_candidates_keep_the_native_semantics_without_parsing() {
        let (_dir, root) = fixture();
        fs::create_dir_all(root.join("review/security")).unwrap();
        fs::write(root.join("review/security/custom.md"), [0xff, 0x00]).unwrap();
        assert_eq!(
            inspect_custom_agents(&[root], false),
            CustomAgentInventory::KeepNative(NativeAgentReason::AgentFilesPresent)
        );
    }

    #[test]
    fn non_markdown_files_do_not_disable_routing() {
        let (_dir, root) = fixture();
        fs::create_dir(&root).unwrap();
        fs::write(root.join("notes.txt"), "not an agent").unwrap();
        assert_eq!(
            inspect_custom_agents(&[root], false),
            CustomAgentInventory::Clear
        );
    }

    #[test]
    fn an_explicit_user_source_is_counted_too() {
        let (_project, project) = fixture();
        let (_user, user) = fixture();
        fs::create_dir_all(&user).unwrap();
        fs::write(user.join("personal.md"), "private prompt not read").unwrap();
        assert_eq!(
            inspect_custom_agents(&[project, user], false),
            CustomAgentInventory::KeepNative(NativeAgentReason::AgentFilesPresent)
        );
    }

    #[test]
    fn invalid_or_non_directory_roots_are_uncertain() {
        assert_eq!(
            inspect_custom_agents(&[PathBuf::from("../agents")], false),
            uncertain()
        );
        let (_dir, root) = fixture();
        fs::write(&root, "not a directory").unwrap();
        assert_eq!(inspect_custom_agents(&[root], false), uncertain());
    }

    #[test]
    fn root_and_entry_bounds_keep_native_instead_of_claiming_no_definitions() {
        let (_dir, root) = fixture();
        fs::create_dir(&root).unwrap();
        fs::write(root.join("one.txt"), "").unwrap();
        let none = Limits {
            entries: 0,
            ..LIMITS
        };
        assert_eq!(
            inspect_with_limits(std::slice::from_ref(&root), false, none),
            uncertain()
        );
        let none = Limits { roots: 0, ..LIMITS };
        assert_eq!(inspect_with_limits(&[root], false, none), uncertain());
    }

    #[test]
    fn depth_and_directory_bounds_are_conservative() {
        let (_dir, root) = fixture();
        fs::create_dir_all(root.join("nested")).unwrap();
        let shallow = Limits { depth: 0, ..LIMITS };
        assert_eq!(
            inspect_with_limits(std::slice::from_ref(&root), false, shallow),
            uncertain()
        );
        let none = Limits {
            directories: 0,
            ..LIMITS
        };
        assert_eq!(inspect_with_limits(&[root], false, none), uncertain());
    }

    #[cfg(unix)]
    #[test]
    fn root_and_nested_symlinks_are_not_followed() {
        use std::os::unix::fs::symlink;
        let (_dir, root) = fixture();
        let (_other_dir, other) = fixture();
        fs::create_dir(&other).unwrap();
        fs::write(other.join("secret.md"), "must not be read").unwrap();
        symlink(&other, &root).unwrap();
        assert_eq!(
            inspect_custom_agents(std::slice::from_ref(&root), false),
            uncertain()
        );
        fs::remove_file(&root).unwrap();
        fs::create_dir(&root).unwrap();
        symlink(&other, root.join("nested")).unwrap();
        assert_eq!(inspect_custom_agents(&[root], false), uncertain());
    }

    #[test]
    fn reason_codes_never_contain_paths_or_agent_content() {
        for reason in [
            NativeAgentReason::ExplicitDefinitions,
            NativeAgentReason::AgentFilesPresent,
            NativeAgentReason::InventoryUncertain,
        ] {
            assert!(!reason.code().contains('/'));
            assert!(CustomAgentInventory::KeepNative(reason).keeps_native());
        }
        assert_eq!(CustomAgentInventory::Clear.reason(), None);
    }
}
