//! The files of the code that look alike: those that look the most like one, and what those that have the same
//! surroundings share.

use serde::Serialize;

use super::algorithms::{compute_multi_signal_similarity, FileSignals, TopScored};
use super::models::{FileSignalRecord, SimilaritySignals};

/// A file that looks like another, and by what.
#[derive(Debug, Clone, Serialize)]
pub struct Twin {
    pub file_path: String,
    pub similarity: f64,
    pub signals: SimilaritySignals,
}

impl From<FileSignalRecord> for FileSignals {
    fn from(file: FileSignalRecord) -> Self {
        Self {
            path: file.path,
            fingerprint: file.fingerprint,
            // Zero says that it was never computed: two such files have nothing in common.
            wl_hash: Some(file.wl_hash).filter(|hash| *hash != 0),
            function_count: file.function_count,
        }
    }
}

/// The files that look the most like one, of all those that it is compared with. It keeps no other.
pub struct Twins<T> {
    of: FileSignals,
    best: TopScored<(Twin, T)>,
    compared: usize,
}

impl<T: Copy> Twins<T> {
    pub fn of(file: FileSignalRecord, most: usize) -> Self {
        Self {
            of: file.into(),
            best: TopScored::new(most),
            compared: 0,
        }
    }

    /// Compares it with these files, but itself; `whose` they are comes with those that are kept.
    pub fn compare(&mut self, mut files: Vec<FileSignalRecord>, whose: T) {
        // Of two that look like it as much, the least path.
        files.sort_unstable_by(|a, b| a.path.cmp(&b.path));
        for file in files {
            if file.path == self.of.path {
                continue;
            }
            self.compared += 1;
            let alike = compute_multi_signal_similarity(&self.of, &file.into());
            let twin = Twin {
                file_path: alike.target,
                similarity: alike.similarity,
                signals: alike.signals,
            };
            self.best.offer(twin.similarity, (twin, whose));
        }
    }

    /// The most alike first, and how many it was compared with.
    pub fn found(self) -> (Vec<(Twin, T)>, usize) {
        (self.best.into_items(), self.compared)
    }
}

/// Where these files are, and how their names end, as far as they share it.
pub fn in_words(files: &[String]) -> String {
    let count = files.len();
    let parts: Vec<Vec<&str>> = files.iter().map(|f| f.split('/').collect()).collect();
    let Some(first) = parts.first() else {
        return "Unknown pattern".to_string();
    };
    let shared = |n: &usize| parts.iter().all(|p| p.get(*n) == first.get(*n));
    let depth = (0..first.len() - 1).take_while(shared).count();
    let directory = first[..depth].join("/");
    let names: Vec<&str> = parts.iter().filter_map(|p| p.last().copied()).collect();
    match (directory.is_empty(), shared_end(&names)) {
        (false, Some(end)) => format!("Files in {directory}/ matching *{end} ({count} files)"),
        (false, None) => format!("Files in {directory}/ with identical topology ({count} files)"),
        (true, Some(end)) => {
            format!("Files matching *{end} with identical topology ({count} files)")
        }
        (true, None) => format!("Structurally identical files ({count} files)"),
    }
}

/// How these names end, when it says more than an extension.
fn shared_end(names: &[&str]) -> Option<String> {
    let (first, others) = names.split_first()?;
    let nth = |name: &str, n: usize| name.chars().rev().nth(n);
    let shared = |n: &usize| others.iter().all(|name| nth(name, *n) == nth(first, *n));
    let length = first.chars().count();
    let common = (0..length).take_while(shared).count();
    let end = first.chars().skip(length - common).collect();
    (!others.is_empty() && common > 3).then_some(end)
}

/// The first values that these vectors share, to two decimals.
pub fn shared_start(vectors: &[Vec<f64>]) -> Option<String> {
    let (first, others) = vectors.split_first()?;
    let said = |value: &f64| format!("{value:.2}");
    let shared = |(n, value): &(usize, &f64)| {
        let mut others = others.iter();
        others.all(|other| other.get(*n).map(said) == Some(said(value)))
    };
    let values = first.iter().enumerate().take_while(shared);
    let values: Vec<String> = values.map(|(_, value)| said(value)).collect();
    (!others.is_empty() && !values.is_empty()).then(|| values.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a_file(path: &str, fingerprint: f64, wl_hash: u64, functions: usize) -> FileSignalRecord {
        FileSignalRecord {
            path: path.to_string(),
            fingerprint: vec![fingerprint, 1.0 - fingerprint],
            wl_hash,
            function_count: functions,
        }
    }

    #[test]
    fn the_most_alike_come_first_and_the_others_are_counted() {
        let mut twins = Twins::of(a_file("a/handlers.rs", 0.8, 100, 10), 2);
        // Itself is none of them, and those of another project come with it.
        let its = vec![
            a_file("a/models.rs", 0.1, 200, 25),
            a_file("a/handlers.rs", 0.8, 100, 10),
        ];
        twins.compare(its, "a");
        let others = vec![
            a_file("b/routes.rs", 0.75, 100, 11),
            a_file("b/handlers.rs", 0.78, 100, 12),
        ];
        twins.compare(others, "b");
        let (found, compared) = twins.found();
        let told: Vec<_> = found.iter().map(|(t, of)| (&*t.file_path, *of)).collect();
        assert_eq!(told, [("b/handlers.rs", "b"), ("b/routes.rs", "b")]);
        assert_eq!(compared, 3);
        assert!(found[0].0.similarity > found[1].0.similarity);
        assert_eq!(found[0].0.signals.wl_hash_match, 1.0);
    }

    #[test]
    fn two_files_that_were_never_hashed_have_no_hash_in_common() {
        let mut twins = Twins::of(a_file("a.rs", 0.5, 0, 3), 5);
        twins.compare(
            vec![a_file("c.rs", 0.5, 0, 3), a_file("b.rs", 0.5, 0, 3)],
            (),
        );
        let (found, _) = twins.found();
        assert!(found.iter().all(|(t, ())| t.signals.wl_hash_match == 0.0));
        // As much alike, the names apart: here the first of them is the least path.
        assert_eq!(found[0].0.file_path, "b.rs");
    }

    #[test]
    fn files_are_described_by_what_they_share() {
        let said =
            |files: &[&str]| in_words(&files.iter().map(|f| f.to_string()).collect::<Vec<_>>());
        assert_eq!(
            said(&["/p/src/api/user_handler.rs", "/p/src/api/plan_handler.rs"]),
            "Files in /p/src/api/ matching *_handler.rs (2 files)"
        );
        assert_eq!(
            said(&["/p/src/a.rs", "/p/src/api/b.rs"]),
            "Files in /p/src/ with identical topology (2 files)"
        );
        assert_eq!(
            said(&["a/one_test.rs", "b/two_test.rs"]),
            "Files matching *_test.rs with identical topology (2 files)"
        );
        assert_eq!(
            said(&["a/é.rs", "b/o.rs"]),
            "Structurally identical files (2 files)"
        );
        assert_eq!(
            said(&["/p/src/a.rs"]),
            "Files in /p/src/ with identical topology (1 files)"
        );
        assert_eq!(said(&[]), "Unknown pattern");
    }

    #[test]
    fn vectors_share_whole_values() {
        let shared = |vectors: &[&[f64]]| {
            shared_start(&vectors.iter().map(|v| v.to_vec()).collect::<Vec<_>>())
        };
        let start = shared(&[&[0.121, 0.45, 0.7], &[0.119, 0.47, 0.7]]);
        assert_eq!(
            start.as_deref(),
            Some("0.12"),
            "and not the first digit of the next one"
        );
        assert_eq!(shared(&[&[0.1], &[0.2]]), None);
        assert_eq!(shared(&[&[0.1, 0.2], &[0.1]]).as_deref(), Some("0.10"));
        assert_eq!(shared(&[&[0.1]]), None, "one alone shares nothing");
    }
}
