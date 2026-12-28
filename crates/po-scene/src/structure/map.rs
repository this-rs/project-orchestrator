//! The code of a project, as a structure: from what the server tells of a folder, in the words of whoever reads.

use po_contract::code::{CodeMap, CodePart, CodePartKind};

use super::{As, Code, Given, Link, Structure, Thing};

/// What the measures of the code are called, and how the files of a folder and the imports that go out of it are said.
pub struct Words<'a> {
    pub symbols: String,
    pub commits: String,
    pub imports: String,
    pub files: &'a dyn Fn(usize) -> String,
    /// How many go out, and how many come in.
    pub outside: &'a dyn Fn([usize; 2]) -> String,
}

/// What is left of a path after that of what holds it; `None` when it is not in it.
fn within<'a>(path: &'a str, holder: &str) -> Option<&'a str> {
    if holder.is_empty() {
        return Some(path);
    }
    path.strip_prefix(holder)?.strip_prefix('/')
}

/// The part that is this path, or the nearest one that holds it.
fn nearest(parts: &[CodePart], path: &str) -> Option<usize> {
    let holds = |it: &CodePart| {
        let is_in = it.kind != CodePartKind::File && within(path, &it.path).is_some();
        it.path == path || is_in
    };
    let all = parts.iter().enumerate().filter(|it| holds(it.1));
    // What is in the small ones of a folder is nearer to them than to the folder.
    let near = all.max_by_key(|(_, it)| (it.path.len(), it.kind == CodePartKind::Rest));
    near.map(|it| it.0).filter(|_| !path.is_empty())
}

/// All that a folder holds, laid out as it was asked for.
pub fn of_map(map: &CodeMap, asked: &Code, words: &Words) -> Result<Structure, Vec<String>> {
    let thing = |it: &CodePart| {
        let holder = it.inside.map_or(&*map.folder, |n| &map.parts[n].path);
        let files = (it.kind != CodePartKind::File).then(|| (words.files)(it.files));
        // No link can show them here: they would look as if they were not.
        let outside = (it.outside != [0, 0]).then(|| (words.outside)(it.outside));
        Thing {
            label: match it.kind {
                // The small ones of a folder have no name: they are so many more of it.
                CodePartKind::Rest => {
                    let folder = it.path.rsplit('/').next().unwrap_or_default();
                    format!("{folder} +{}", it.files).trim_start().to_string()
                }
                _ => within(&it.path, holder).unwrap_or(&it.path).to_string(),
            },
            text: files
                .into_iter()
                .chain(outside)
                .collect::<Vec<_>>()
                .join(" · "),
            inside: it.inside,
            size: Some(it.symbols as f64),
            height: it.commits,
            ..Thing::default()
        }
    };
    let link = |it: &[usize; 3]| Link {
        from: it[0],
        to: it[1],
        weight: it[2] as f64,
        is_flow: false,
    };
    let given = |how| Given {
        title: match asked.title.is_empty() {
            true => asked.project.clone(),
            false => asked.title.clone(),
        },
        caption: asked.caption.clone(),
        how: Some(how),
        measures: [
            words.symbols.clone(),
            if map.is_counted {
                words.commits.clone()
            } else {
                String::new()
            },
            String::new(),
            words.imports.clone(),
        ],
        things: map.parts.iter().map(thing).collect(),
        links: map.links.iter().map(link).collect(),
        chosen: nearest(&map.parts, &asked.chosen),
    };
    // Code whose imports go round has no first one: it is seen as a city, whoever asked for something else.
    let how = asked.how.unwrap_or(As::City);
    given(how).made().or_else(|_| given(As::City).made())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(path: &str, inside: Option<usize>, kind: CodePartKind) -> CodePart {
        CodePart {
            path: path.into(),
            inside,
            kind,
            files: 3,
            symbols: 5,
            commits: None,
            outside: [0, 0],
        }
    }

    #[test]
    fn what_is_chosen_is_the_nearest_that_is_seen() {
        use CodePartKind::{File, Folder, Rest};
        let parts = [
            part("src/chat", None, Folder),
            part("src/chatter.rs", None, File),
            part("src/chat/manager.rs", Some(0), File),
            part("src/chat", Some(0), Rest),
        ];
        assert_eq!(nearest(&parts, "src/chat/manager.rs"), Some(2));
        assert_eq!(nearest(&parts, "src/chat/small.rs"), Some(3));
        assert_eq!(nearest(&parts, "src/chatter.rs"), Some(1));
        assert_eq!(nearest(&parts, "src/chats.rs"), None);
        assert_eq!(nearest(&parts, "docs/a.md"), None);
        assert_eq!(nearest(&parts, ""), None);
    }
}
