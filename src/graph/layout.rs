//! How the code of a project is laid out, from its files alone: the languages, the modules, the files that nothing is
//! linked to. One implementation for every store: a store lists the files, and says how much each holds.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::neo4j::models::FileShapeNode;

/// How deep the directory of a module is, from that of its project.
const DEPTH: usize = 2;
/// How many modules and files without a link are shown: the largest, and the first.
const SHOWN: usize = 50;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LanguageStats {
    pub language: String,
    pub file_count: usize,
    pub function_count: usize,
    pub struct_count: usize,
}

/// A directory, with all that is under it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ModuleInfo {
    pub path: String,
    pub files: usize,
    pub functions: usize,
}

/// The layout of one project, or of several put together.
#[derive(Debug, Default)]
pub struct Layout {
    total: usize,
    languages: BTreeMap<String, [usize; 3]>,
    modules: BTreeMap<String, [usize; 2]>,
    alone: Vec<String>,
}

impl Layout {
    /// Adds the files of a project that is in `root`. Its modules are named from there, after `name` when one is given.
    pub fn add(&mut self, files: &[FileShapeNode], root: &str, name: Option<&str>) {
        for file in files {
            self.total += 1;
            let of_language = self.languages.entry(file.language.clone()).or_default();
            let holds = [1, file.functions, file.structs];
            of_language
                .iter_mut()
                .zip(holds)
                .for_each(|(sum, n)| *sum += n);

            let inside = file.path.strip_prefix(root).unwrap_or(&file.path);
            let inside: Vec<&str> = inside.split('/').filter(|part| !part.is_empty()).collect();
            let (_, directories) = inside.split_last().unwrap_or((&"", &[]));
            let module = name
                .into_iter()
                .chain(directories.iter().copied().take(DEPTH));
            let module = module.collect::<Vec<_>>().join("/");
            // What is at the root is in no module.
            if !directories.is_empty() {
                let of_module = self.modules.entry(module).or_default();
                of_module[0] += 1;
                of_module[1] += file.functions;
            }
            // As the health of the code counts them.
            if !file.linked && file.functions == 0 {
                self.alone.push(file.path.clone());
            }
        }
    }

    pub fn total_files(&self) -> usize {
        self.total
    }

    /// Those with the most files first.
    pub fn languages(&self) -> Vec<LanguageStats> {
        let stats =
            |(language, [files, functions, structs]): (&String, &[usize; 3])| LanguageStats {
                language: language.clone(),
                file_count: *files,
                function_count: *functions,
                struct_count: *structs,
            };
        let mut languages: Vec<_> = self.languages.iter().map(stats).collect();
        languages.sort_by_key(|language| std::cmp::Reverse(language.file_count));
        languages
    }

    /// Those with the most files first.
    pub fn modules(&self) -> Vec<ModuleInfo> {
        let module = |(path, [files, functions]): (&String, &[usize; 2])| ModuleInfo {
            path: path.clone(),
            files: *files,
            functions: *functions,
        };
        let mut modules: Vec<_> = self.modules.iter().map(module).collect();
        modules.sort_by_key(|module| std::cmp::Reverse(module.files));
        modules.truncate(SHOWN);
        modules
    }

    /// Those that import nothing, that nothing imports, and that hold no function; and how many there are.
    pub fn alone(&self) -> (Vec<String>, usize) {
        let shown = self.alone.iter().take(SHOWN).cloned().collect();
        (shown, self.alone.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, language: &str, functions: usize, linked: bool) -> FileShapeNode {
        FileShapeNode {
            path: path.into(),
            project_id: None,
            language: language.into(),
            functions,
            structs: functions / 2,
            linked,
        }
    }

    #[test]
    fn the_layout_of_a_project_says_what_its_files_hold() {
        let mut layout = Layout::default();
        let files = [
            file("/w/src/api/routes.rs", "rust", 3, true),
            file("/w/src/api/deep/down/one.rs", "rust", 4, true),
            file("/w/src/lib.rs", "rust", 0, true),
            file("/w/build.rs", "rust", 1, false),
            file("/w/docs/guide.md", "markdown", 0, false),
        ];
        layout.add(&files, "/w", None);
        assert_eq!(layout.total_files(), 5);
        let languages = layout.languages().into_iter();
        let languages: Vec<_> = languages
            .map(|l| (l.language, l.file_count, l.function_count, l.struct_count))
            .collect();
        let expected = [
            ("rust".to_string(), 4, 8, 3),
            ("markdown".to_string(), 1, 0, 0),
        ];
        assert_eq!(languages, expected);
        let modules = layout.modules().into_iter();
        let modules: Vec<_> = modules.map(|m| (m.path, m.files, m.functions)).collect();
        let expected = [("src/api", 2, 7), ("docs", 1, 0), ("src", 1, 0)];
        assert_eq!(
            modules,
            expected.map(|(path, files, functions)| (path.to_string(), files, functions))
        );
        assert_eq!(layout.alone(), (vec!["/w/docs/guide.md".to_string()], 1));

        // Of two projects, each names its modules.
        layout.add(
            &[file("/v/src/main.rs", "rust", 1, true)],
            "/v",
            Some("other"),
        );
        assert_eq!(layout.languages()[0].file_count, 5);
        assert!(layout.modules().iter().any(|m| m.path == "other/src"));
    }
}
