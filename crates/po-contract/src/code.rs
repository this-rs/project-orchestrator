//! The code of a project, as one sees it from above.

use serde::{Deserialize, Serialize};

/// A folder of a project, and what is in it: as deep as there is room for, the biggest first.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CodeMap {
    /// From the directory of the project; empty for all of it.
    pub folder: String,
    /// How many files are under it.
    pub files: usize,
    /// Whether the commits of the files were counted: without that, no part says any.
    pub is_counted: bool,
    /// What holds others is before them.
    pub parts: Vec<CodePart>,
    /// Which part imports which one, and how many times: the places of two parts that hold none here, and a count.
    pub links: Vec<[usize; 3]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodePart {
    /// From the directory of the project. For what is left of a folder, that of the folder.
    pub path: String,
    /// The place of the part that holds it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inside: Option<usize>,
    pub kind: CodePartKind,
    /// How many files it stands for.
    pub files: usize,
    /// How many functions and types they hold.
    pub symbols: usize,
    /// How many commits changed each of them, on average.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commits: Option<f64>,
    /// How many imports go out of the folder of the map, and how many come from there: no link shows them.
    #[serde(default, skip_serializing_if = "is_nothing")]
    pub outside: [usize; 2],
}

fn is_nothing(outside: &[usize; 2]) -> bool {
    *outside == [0, 0]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodePartKind {
    /// What it holds is after it, or it is too small for that here: one can ask for it alone.
    Folder,
    File,
    /// The small ones of a folder, together.
    Rest,
}
