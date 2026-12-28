//! The code of a project seen from above: its folders and its files, as deep as there is room for, how much each holds, how
//! often it changes, and what imports what. One implementation for every store, from the files that it lists.

use std::collections::{BinaryHeap, HashMap};

use po_contract::code::{CodeMap, CodePart, CodePartKind};

use crate::neo4j::models::FileShapeNode;

/// How many parts there are at most: more could not be told from each other in a picture.
const PARTS: usize = 260;
/// How many of what a folder holds are seen by themselves: the biggest.
const EACH: usize = 24;
/// The same for the folder that one asks for: one asks for it to see what is in it.
const OF_IT: usize = 120;
/// How many folders are around a part at most.
const DEPTH: usize = 5;
/// The strongest links.
const LINKS: usize = 5_000;

/// What the store knows of the code of a project.
pub struct Known<'a> {
    pub files: &'a [FileShapeNode],
    /// The files whose commits were counted, and how many there are.
    pub commits: &'a [(String, i64)],
    /// Which file imports which one.
    pub imports: &'a [(String, String)],
    /// The directory of the project, as the paths start.
    pub root: &'a str,
}

/// A folder or a file, with all that is under it.
#[derive(Default)]
struct Node<'a> {
    name: &'a str,
    parent: usize,
    children: Vec<usize>,
    is_file: bool,
    files: usize,
    symbols: usize,
    commits: i64,
}

/// All of them: the first one is the directory of the project.
struct Tree<'a> {
    nodes: Vec<Node<'a>>,
    by_path: HashMap<&'a str, usize>,
}

impl<'a> Tree<'a> {
    fn of(known: &Known<'a>) -> Self {
        let commits: HashMap<&str, i64> = known.commits.iter().map(|it| (&*it.0, it.1)).collect();
        let mut nodes = vec![Node::default()];
        let (mut by_path, mut named) = (HashMap::new(), HashMap::new());
        for file in known.files {
            let commits = commits.get(&*file.path).copied().unwrap_or(0).max(0);
            let symbols = file.functions + file.structs;
            let inside = file.path.strip_prefix(known.root).unwrap_or(&file.path);
            let mut at = 0;
            let mut names = inside.split('/').filter(|it| !it.is_empty()).peekable();
            let count = |node: &mut Node| {
                node.files += 1;
                node.symbols += symbols;
                node.commits += commits;
            };
            count(&mut nodes[0]);
            while let Some(name) = names.next() {
                let is_file = names.peek().is_none();
                at = *named.entry((at, name, is_file)).or_insert_with(|| {
                    let parent = at;
                    let new = nodes.len();
                    nodes.push(Node {
                        name,
                        parent,
                        is_file,
                        ..Node::default()
                    });
                    nodes[parent].children.push(new);
                    new
                });
                count(&mut nodes[at]);
            }
            by_path.insert(&*file.path, at);
        }
        Self { nodes, by_path }
    }

    fn path(&self, mut at: usize) -> String {
        let mut names = Vec::new();
        while at != 0 {
            names.push(self.nodes[at].name);
            at = self.nodes[at].parent;
        }
        names.reverse();
        names.join("/")
    }

    fn folder(&self, path: &str) -> Option<usize> {
        path.split('/')
            .filter(|it| !it.is_empty())
            .try_fold(0, |at, name| {
                let is_it =
                    |it: &&usize| self.nodes[**it].name == name && !self.nodes[**it].is_file;
                self.nodes[at].children.iter().find(is_it).copied()
            })
    }

    /// A folder that holds nothing but another one is not seen by itself.
    fn through(&self, mut at: usize) -> usize {
        while let [only] = self.nodes[at].children[..] {
            if self.nodes[only].is_file {
                break;
            }
            at = only;
        }
        at
    }

    /// The biggest first, and always in the same order.
    fn by_size(&self, at: usize) -> Vec<usize> {
        let mut all = self.nodes[at].children.clone();
        let weight = |n: &usize| (self.nodes[*n].symbols, self.nodes[*n].files);
        all.sort_by(|a, b| {
            weight(b)
                .cmp(&weight(a))
                .then_with(|| self.nodes[*a].name.cmp(self.nodes[*b].name))
        });
        all
    }
}

/// The part of `folder`; `None` when there is no such folder.
pub fn map(known: &Known, folder: &str) -> Option<CodeMap> {
    let tree = Tree::of(known);
    let top = tree.folder(folder)?;
    let is_counted = !known.commits.is_empty();
    let mut parts: Vec<CodePart> = Vec::new();
    // Which part each node is seen as.
    let mut seen: HashMap<usize, usize> = HashMap::new();
    let part = |path: String, inside, kind, all: &[usize]| {
        let sum = |of: fn(&Node) -> usize| all.iter().map(|n| of(&tree.nodes[*n])).sum::<usize>();
        let files = sum(|it| it.files);
        let commits: i64 = all.iter().map(|n| tree.nodes[*n].commits).sum();
        // One digit is enough for a height.
        let mean = |files: usize| (commits as f64 / files as f64 * 10.0).round() / 10.0;
        CodePart {
            path,
            inside,
            kind,
            files,
            symbols: sum(|it| it.symbols),
            commits: (is_counted && files > 0).then(|| mean(files)),
            outside: [0, 0],
        }
    };
    // The biggest folders are opened first, for as long as there is room.
    let mut to_open = BinaryHeap::from([(usize::MAX, usize::MAX, 0_usize, top)]);
    while let Some((_, _, deep, node)) = to_open.pop() {
        let inside = seen.get(&node).copied();
        let all = tree.by_size(tree.through(node));
        // One that would be alone among the small ones is seen by itself.
        let each = if node == top { OF_IT } else { EACH };
        let own = if all.len() <= each + 1 {
            all.len()
        } else {
            each
        };
        let (own, rest) = all.split_at(own);
        let more = own.len() + usize::from(!rest.is_empty());
        if inside.is_some() && parts.len() + more > PARTS {
            continue;
        }
        for n in own {
            let it = &tree.nodes[*n];
            let kind = if it.is_file {
                CodePartKind::File
            } else {
                CodePartKind::Folder
            };
            seen.insert(*n, parts.len());
            parts.push(part(tree.path(*n), inside, kind, &[*n]));
            if !it.is_file && deep + 1 < DEPTH {
                to_open.push((it.symbols, it.files, deep + 1, *n));
            }
        }
        if !rest.is_empty() {
            rest.iter().for_each(|n| {
                seen.insert(*n, parts.len());
            });
            let path = tree.path(tree.through(node));
            parts.push(part(path, inside, CodePartKind::Rest, rest));
        }
    }
    // A part that holds others is not what imports: the nearest one that is seen is found from each file.
    let of = |path: &str| {
        let mut at = *tree.by_path.get(path)?;
        while at != 0 {
            if let Some(part) = seen.get(&at) {
                return Some(*part);
            }
            at = tree.nodes[at].parent;
        }
        None
    };
    let mut links: HashMap<(usize, usize), usize> = HashMap::new();
    // What goes out of the folder is counted, on the part and on those that hold it.
    let mut goes_out = |part: Option<usize>, way: usize| {
        let mut at = part;
        while let Some(part) = at {
            parts[part].outside[way] += 1;
            at = parts[part].inside;
        }
    };
    for (from, to) in known.imports {
        let is_known = [from, to]
            .iter()
            .all(|it| tree.by_path.contains_key(&***it));
        match (of(from), of(to)) {
            (Some(from), Some(to)) if from != to => *links.entry((from, to)).or_default() += 1,
            (from, None) if is_known => goes_out(from, 0),
            (None, to) if is_known => goes_out(to, 1),
            _ => {}
        }
    }
    let mut links: Vec<[usize; 3]> = links.into_iter().map(|((a, b), n)| [a, b, n]).collect();
    links.sort_by_key(|[from, to, many]| (std::cmp::Reverse(*many), *from, *to));
    links.truncate(LINKS);
    Some(CodeMap {
        folder: tree.path(top),
        files: tree.nodes[top].files,
        is_counted,
        parts,
        links,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, symbols: usize) -> FileShapeNode {
        FileShapeNode {
            path: path.into(),
            project_id: None,
            language: "rust".into(),
            functions: symbols,
            structs: 0,
            linked: false,
        }
    }

    fn seen(map: &CodeMap) -> Vec<(&str, Option<usize>, CodePartKind, usize)> {
        let one = |it: &'_ CodePart| (it.inside, it.kind, it.symbols);
        let all = map.parts.iter();
        all.map(|it| (&*it.path, one(it).0, one(it).1, one(it).2))
            .collect()
    }

    #[test]
    fn a_folder_holds_what_is_in_it_and_the_biggest_comes_first() {
        use CodePartKind::{File, Folder};
        let files = [
            file("/w/src/chat/manager.rs", 90),
            file("/w/src/chat/types.rs", 10),
            file("/w/src/lib.rs", 5),
            file("/w/build.rs", 1),
        ];
        let commits = [
            ("/w/src/chat/manager.rs".into(), 7),
            ("/w/build.rs".into(), 2),
        ];
        let imports = [
            ("/w/src/lib.rs".into(), "/w/src/chat/manager.rs".into()),
            ("/w/src/lib.rs".into(), "/w/nowhere.rs".into()),
        ];
        let known = Known {
            files: &files,
            commits: &commits,
            imports: &imports,
            root: "/w",
        };
        let all = map(&known, "").unwrap();
        assert_eq!(
            seen(&all),
            [
                ("src", None, Folder, 105),
                ("build.rs", None, File, 1),
                ("src/chat", Some(0), Folder, 100),
                ("src/lib.rs", Some(0), File, 5),
                ("src/chat/manager.rs", Some(2), File, 90),
                ("src/chat/types.rs", Some(2), File, 10),
            ]
        );
        assert_eq!((all.files, all.is_counted), (4, true));
        assert_eq!(all.links, [[3, 4, 1]]);
        // Seven commits, on two files.
        assert_eq!(all.parts[2].commits, Some(3.5));

        let chat = map(&known, "/src/chat/").unwrap();
        assert_eq!((&*chat.folder, chat.files), ("src/chat", 2));
        assert_eq!(chat.parts[0].path, "src/chat/manager.rs");
        assert_eq!(chat.parts[0].inside, None);
        // What a file of the folder is linked to elsewhere is counted.
        assert_eq!((chat.links.len(), chat.parts[0].outside), (0, [0, 1]));
        assert_eq!(all.parts[4].outside, [0, 0]);
        assert_eq!(map(&known, "src/nothing"), None);
        assert_eq!(map(&known, "src/lib.rs"), None);
        let uncounted = map(
            &Known {
                commits: &[],
                ..known
            },
            "",
        )
        .unwrap();
        assert!(!uncounted.is_counted && uncounted.parts.iter().all(|it| it.commits.is_none()));
    }

    #[test]
    fn a_folder_that_only_holds_another_one_is_not_seen_by_itself() {
        let files = [
            file("main/java/com/acme/A.java", 3),
            file("main/java/com/acme/B.java", 2),
        ];
        let known = Known {
            files: &files,
            commits: &[],
            imports: &[],
            root: "",
        };
        let all = map(&known, "").unwrap();
        let paths: Vec<_> = all.parts.iter().map(|it| &*it.path).collect();
        assert_eq!(
            paths,
            ["main/java/com/acme/A.java", "main/java/com/acme/B.java"]
        );
    }

    #[test]
    fn there_is_never_more_than_one_can_see_and_nothing_is_left_out_without_a_word() {
        let mut files = Vec::new();
        for folder in 0..40 {
            for n in 0..60 {
                files.push(file(&format!("d{folder}/f{n}.rs"), 1 + (folder * n) % 17));
            }
        }
        let far = |n: usize| {
            (
                format!("d{}/f{}.rs", n % 40, n % 60),
                "d3/f59.rs".to_string(),
            )
        };
        let imports: Vec<_> = (0..400).map(far).collect();
        let known = Known {
            files: &files,
            commits: &[],
            imports: &imports,
            root: "",
        };
        let all = map(&known, "").unwrap();
        assert!(all.parts.len() <= PARTS, "{}", all.parts.len());
        let holds = |n: usize| all.parts.iter().any(|it| it.inside == Some(n));
        // Those that hold no other one here stand for all the files.
        let ends = (0..all.parts.len()).filter(|n| !holds(*n));
        let (mut files_seen, mut symbols) = (0, 0);
        for n in ends {
            files_seen += all.parts[n].files;
            symbols += all.parts[n].symbols;
        }
        assert_eq!(files_seen, 2_400);
        assert_eq!(symbols, files.iter().map(|it| it.functions).sum::<usize>());
        let rest = all.parts.iter().filter(|it| it.kind == CodePartKind::Rest);
        assert!(rest.clone().count() > 1 && rest.clone().all(|it| it.files > 1));
        for [from, to, _] in &all.links {
            assert!(!holds(*from) && !holds(*to) && from != to);
        }
        assert_eq!(map(&known, "").unwrap(), all);
        // Asked for alone, a folder is seen whole.
        let one = map(&known, "d7").unwrap();
        assert_eq!((one.files, one.parts.len()), (60, 60));
    }
}
