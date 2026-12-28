//! The directory of this PO: what it keeps outside its base. `config.yaml`, the identity key, the vault, the documents,
//! the transcripts, the journals, the tokens and the rules of its sessions, and the directories they work in.
//!
//! It is the one the platform gives to an application, the same for every PO of an account. `PO_APP_DIR` names another,
//! for a second PO beside the first: on one directory the two would share a vault and an identity, and each would sweep
//! what the sessions of the other left. A PO told its directory is also a guest on the machine: it leaves the
//! configuration of Claude Code, which names the first, as it is ([`is_beside`]).
//!
//! The desktop application does not read this variable: it is the first.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// The variable that names the directory.
pub const VARIABLE: &str = "PO_APP_DIR";

/// The directory without a configuration directory, in the home.
const IN_THE_HOME: &str = ".project-orchestrator";

/// The directory told by `PO_APP_DIR`, absolute: a relative one is taken from where the server was started.
pub fn told() -> Option<PathBuf> {
    absolute(std::env::var_os(VARIABLE))
}

fn absolute(told: Option<OsString>) -> Option<PathBuf> {
    let told = told.filter(|told| !told.is_empty())?;
    std::path::absolute(told).ok()
}

/// Whether this PO runs beside the one of the account.
pub fn is_beside() -> bool {
    told().is_some()
}

/// The directory of the PO of the account, whatever this one was told:
/// - macOS: `~/Library/Application Support/project-orchestrator`
/// - Linux: `~/.config/project-orchestrator`
/// - Windows: `%APPDATA%\ProjectOrchestrator`
/// - without a configuration directory: `~/.project-orchestrator`
pub fn of_the_account() -> Option<PathBuf> {
    in_places(dirs::config_dir(), dirs::home_dir())
}

fn in_places(config: Option<PathBuf>, home: Option<PathBuf>) -> Option<PathBuf> {
    let name = match cfg!(target_os = "windows") {
        true => "ProjectOrchestrator",
        false => "project-orchestrator",
    };
    let config = config.map(|config| config.join(name));
    config.or_else(|| home.map(|home| home.join(IN_THE_HOME)))
}

/// The directory of this PO, when there is a home to look in.
pub fn find() -> Option<PathBuf> {
    told().or_else(of_the_account)
}

/// The directory of this PO; without any home, one where the server was started.
pub fn get() -> PathBuf {
    find().unwrap_or_else(|| Path::new(IN_THE_HOME).to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_directory_told_is_taken_whole_and_an_empty_one_is_none() {
        let told = std::env::temp_dir().join("po-beside");
        assert_eq!(absolute(Some(told.clone().into())), Some(told));
        assert_eq!(absolute(Some("".into())), None);
        assert_eq!(absolute(None), None);
    }

    /// A relative one would be another directory for each program that reads it.
    #[test]
    fn a_relative_directory_is_taken_from_where_the_server_was_started() {
        let got = absolute(Some("beside".into())).unwrap();
        assert!(got.is_absolute(), "{}", got.display());
        assert!(got.ends_with("beside"));
    }

    #[test]
    fn the_directory_of_the_account_is_the_platforms_then_the_home() {
        let (config, home) = (PathBuf::from("/c"), PathBuf::from("/h"));
        let with = in_places(Some(config.clone()), Some(home.clone())).unwrap();
        assert!(with.starts_with(&config), "{}", with.display());
        assert_eq!(
            in_places(None, Some(home)),
            Some(PathBuf::from("/h/.project-orchestrator"))
        );
        assert_eq!(in_places(None, None), None);
    }
}
