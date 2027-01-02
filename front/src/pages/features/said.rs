//! The entities of a feature, in words: what they are, what they do in it, and how much they matter there.

use std::cmp::Reverse;

use icondata_core::Icon;
use icondata_lu as lu;
use po_contract::features::EntitySeen;

use crate::tr;
use crate::ui::{Tone, words};

/// What an entity is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Function,
    File,
    Struct,
    Trait,
    Enum,
    Other,
}

impl Kind {
    /// Those that one can add.
    pub const ALL: [Self; 5] = [
        Self::Function,
        Self::File,
        Self::Struct,
        Self::Trait,
        Self::Enum,
    ];

    pub fn of(wire: &str) -> Self {
        let is_it = |it: &Self| it.wire().eq_ignore_ascii_case(wire);
        Self::ALL.into_iter().find(is_it).unwrap_or(Self::Other)
    }

    pub fn wire(self) -> &'static str {
        match self {
            Self::Function => "function",
            Self::File => "file",
            Self::Struct => "struct",
            Self::Trait => "trait",
            Self::Enum => "enum",
            Self::Other => "other",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            Self::Function => lu::LuSquareFunction,
            Self::File => lu::LuFileCode,
            Self::Struct | Self::Enum => lu::LuDatabase,
            Self::Trait => lu::LuPuzzle,
            Self::Other => lu::LuPackage,
        }
    }

    pub fn word(self) -> String {
        match self {
            Self::Function => tr!("featureGraphs.types.function"),
            Self::File => tr!("featureGraphs.types.file"),
            Self::Struct => tr!("featureGraphs.types.struct"),
            Self::Trait => tr!("featureGraphs.types.trait"),
            Self::Enum => tr!("featureGraphs.types.enum"),
            Self::Other => tr!("featureGraphs.types.other"),
        }
    }

    pub fn many(self) -> String {
        match self {
            Self::Function => tr!("featureGraphs.typePlurals.function"),
            Self::File => tr!("featureGraphs.typePlurals.file"),
            Self::Struct => tr!("featureGraphs.typePlurals.struct"),
            Self::Trait => tr!("featureGraphs.typePlurals.trait"),
            Self::Enum => tr!("featureGraphs.typePlurals.enum"),
            Self::Other => tr!("featureGraphs.types.other"),
        }
    }
}

/// What an entity does in the feature, the one that says most of it first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    EntryPoint,
    CoreLogic,
    ApiSurface,
    DataModel,
    TraitContract,
    Support,
    /// Nobody said it.
    None,
}

impl Role {
    pub const ALL: [Self; 7] = [
        Self::EntryPoint,
        Self::CoreLogic,
        Self::ApiSurface,
        Self::DataModel,
        Self::TraitContract,
        Self::Support,
        Self::None,
    ];

    pub fn of(wire: Option<&str>) -> Self {
        let is_it = |it: &Self| Some(it.wire()) == wire;
        Self::ALL.into_iter().find(is_it).unwrap_or(Self::None)
    }

    pub fn wire(self) -> &'static str {
        match self {
            Self::EntryPoint => "entry_point",
            Self::CoreLogic => "core_logic",
            Self::ApiSurface => "api_surface",
            Self::DataModel => "data_model",
            Self::TraitContract => "trait_contract",
            Self::Support => "support",
            Self::None => "",
        }
    }

    pub fn word(self) -> String {
        match self {
            Self::EntryPoint => tr!("featureGraphs.roles.entry_point.word"),
            Self::CoreLogic => tr!("featureGraphs.roles.core_logic.word"),
            Self::ApiSurface => tr!("featureGraphs.roles.api_surface.word"),
            Self::DataModel => tr!("featureGraphs.roles.data_model.word"),
            Self::TraitContract => tr!("featureGraphs.roles.trait_contract.word"),
            Self::Support => tr!("featureGraphs.roles.support.word"),
            Self::None => tr!("featureGraphs.roles.other.word"),
        }
    }

    pub fn many(self) -> String {
        match self {
            Self::EntryPoint => tr!("featureGraphs.roles.entry_point.label"),
            Self::CoreLogic => tr!("featureGraphs.roles.core_logic.label"),
            Self::ApiSurface => tr!("featureGraphs.roles.api_surface.label"),
            Self::DataModel => tr!("featureGraphs.roles.data_model.label"),
            Self::TraitContract => tr!("featureGraphs.roles.trait_contract.label"),
            Self::Support => tr!("featureGraphs.roles.support.label"),
            Self::None => tr!("featureGraphs.roles.other.label"),
        }
    }

    pub fn means(self) -> String {
        match self {
            Self::EntryPoint => tr!("featureGraphs.roles.entry_point.description"),
            Self::CoreLogic => tr!("featureGraphs.roles.core_logic.description"),
            Self::ApiSurface => tr!("featureGraphs.roles.api_surface.description"),
            Self::DataModel => tr!("featureGraphs.roles.data_model.description"),
            Self::TraitContract => tr!("featureGraphs.roles.trait_contract.description"),
            Self::Support => tr!("featureGraphs.roles.support.description"),
            Self::None => String::new(),
        }
    }

    /// Its colour on the scene.
    pub fn color(self) -> &'static str {
        match self {
            Self::EntryPoint => "#fbbf24",
            Self::CoreLogic => "#818cf8",
            Self::ApiSurface => "#38bdf8",
            Self::DataModel => "#a78bfa",
            Self::TraitContract => "#34d399",
            Self::Support | Self::None => "#7f88a8",
        }
    }
}

/// How much it matters there, in a word.
pub fn matters(score: f64) -> (Tone, String) {
    match score {
        0.66.. => (Tone::Info, tr!("featureGraphs.importance.key")),
        0.33.. => (Tone::Neutral, tr!("featureGraphs.importance.supporting")),
        _ => (Tone::Muted, tr!("featureGraphs.importance.minor")),
    }
}

/// What the code calls it, without where it is.
pub fn code_name(it: &EntitySeen) -> String {
    let name = it.name.as_deref().filter(|it| !it.is_empty());
    let name = name.unwrap_or(&it.entity_id);
    words::last_of(name).to_string()
}

/// Its title: a file keeps its name, the rest is said in words.
pub fn title(it: &EntitySeen) -> String {
    match Kind::of(&it.entity_type) {
        Kind::File => code_name(it),
        _ => words::of_code(&code_name(it)),
    }
}

/// The first sentence of what the code says of it.
pub fn sentence(it: &EntitySeen) -> Option<String> {
    let says = words::gist(it.docstring.as_deref()?);
    let ends = says
        .char_indices()
        .filter(|(_, letter)| matches!(letter, '.' | '!' | '?'));
    // `a.rs` ends no sentence.
    let mut ends = ends.map(|(at, _)| at + 1);
    let end = ends.find(|at| says[*at..].chars().next().is_none_or(char::is_whitespace));
    let first = &says[..end.unwrap_or(says.len())];
    (!first.is_empty()).then(|| first.to_string())
}

/// The file that it is in: itself when it is one.
pub fn file(it: &EntitySeen) -> Option<&str> {
    let is_file = Kind::of(&it.entity_type) == Kind::File;
    let itself = is_file.then_some(&*it.entity_id);
    it.file_path.as_deref().or(itself)
}

/// A file by its place in the project: `src/a.rs`.
pub fn within<'a>(path: &'a str, root: &str) -> &'a str {
    let rest = path.strip_prefix(root.trim_end_matches('/'));
    let rest = rest.and_then(|it| it.strip_prefix('/'));
    rest.filter(|_| !root.is_empty()).unwrap_or(path)
}

/// Where it is written: `src/a.rs:12`.
pub fn place(it: &EntitySeen, root: &str) -> Option<String> {
    let file = within(file(it)?, root);
    Some(match it.line_start {
        Some(line) => format!("{file}:{line}"),
        None => file.to_string(),
    })
}

/// What says which one it is, in an address.
pub fn key(it: &EntitySeen) -> String {
    format!("{}:{}", it.entity_type.to_lowercase(), it.entity_id)
}

/// Whether some words are said of it.
pub fn holds(it: &EntitySeen, words: &str) -> bool {
    let words = words.to_lowercase();
    let said = |text: &str| text.to_lowercase().contains(&words);
    let known = [&it.name, &it.file_path, &it.docstring, &it.signature];
    words.is_empty()
        || said(&it.entity_id)
        || said(&title(it))
        || known.into_iter().flatten().any(|it| said(it))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    Role,
    File,
    Kind,
}

impl By {
    pub const ALL: [Self; 3] = [Self::Role, Self::File, Self::Kind];

    pub fn word(self) -> String {
        match self {
            Self::Role => tr!("featureGraphs.browser.role"),
            Self::File => tr!("featureGraphs.browser.file"),
            Self::Kind => tr!("featureGraphs.browser.type"),
        }
    }
}

/// Some entities under a name, and what that name means.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub title: String,
    pub means: String,
    pub entities: Vec<EntitySeen>,
}

/// The entities in groups, those that matter most first in each; those of a file, as they are written there.
pub fn groups(entities: Vec<EntitySeen>, by: By, root: &str) -> Vec<Group> {
    let mut entities = entities;
    let much = |it: &EntitySeen| (it.importance_score.unwrap_or(0.0) * 1e6) as i64;
    entities.sort_by_cached_key(|it| {
        // What is written first in a file, and the file itself before it.
        let line = (by == By::File).then(|| it.line_start.map_or(0, |line| line + 1));
        (line, Reverse(much(it)), title(it))
    });
    let rank = |it: &EntitySeen| match by {
        By::Role => (Role::of(it.role.as_deref()) as usize, String::new()),
        By::Kind => (Kind::of(&it.entity_type) as usize, String::new()),
        // What is in no file that one knows comes last.
        By::File => match file(it) {
            Some(path) => (0, path.to_string()),
            None => (1, String::new()),
        },
    };
    let mut all = std::collections::BTreeMap::<_, Vec<EntitySeen>>::new();
    for it in entities {
        all.entry(rank(&it)).or_default().push(it);
    }
    let named = |((n, path), entities): ((usize, String), Vec<EntitySeen>)| {
        let first = &entities[0];
        let (title, means) = match by {
            By::Role => {
                let role = Role::of(first.role.as_deref());
                (role.many(), role.means())
            }
            By::Kind => (Kind::of(&first.entity_type).many(), String::new()),
            By::File if n == 0 => (within(&path, root).to_string(), String::new()),
            By::File => (tr!("featureGraphs.browser.noFile"), String::new()),
        };
        Group {
            title,
            means,
            entities,
        }
    };
    all.into_iter().map(named).collect()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub fn an_entity(kind: &str, id: &str, role: &str, much: f64) -> EntitySeen {
        EntitySeen {
            entity_type: kind.into(),
            entity_id: id.into(),
            name: None,
            role: Some(role.into()).filter(|it: &String| !it.is_empty()),
            importance_score: Some(much),
            file_path: None,
            docstring: None,
            signature: None,
            line_start: None,
            visibility: None,
        }
    }

    #[test]
    fn a_kind_is_known_however_it_is_written() {
        assert_eq!(Kind::of("Function"), Kind::Function);
        assert_eq!(Kind::of("struct"), Kind::Struct);
        assert_eq!(Kind::of("Module"), Kind::Other);
        assert_eq!(Role::of(Some("data_model")), Role::DataModel);
        assert_eq!(Role::of(Some("whim")), Role::None);
        assert_eq!(Role::of(None), Role::None);
    }

    #[test]
    fn it_says_what_the_code_says_of_it() {
        let mut it = an_entity("Function", "send_message", "", 0.0);
        assert_eq!(title(&it), "Send message");
        assert_eq!(sentence(&it), None);
        it.docstring = Some("Writes `a.rs` once. Then\nmore of it.".into());
        assert_eq!(sentence(&it).as_deref(), Some("Writes a.rs once."));
        it.docstring = Some("No end".into());
        assert_eq!(sentence(&it).as_deref(), Some("No end"));
        assert_eq!(place(&it, ""), None);
        (it.file_path, it.line_start) = (Some("src/a.rs".into()), Some(12));
        assert_eq!(place(&it, "").as_deref(), Some("src/a.rs:12"));
        it.file_path = Some("/work/po/src/a.rs".into());
        assert_eq!(place(&it, "/work/po/").as_deref(), Some("src/a.rs:12"));
        assert_eq!(
            place(&it, "/work/p").as_deref(),
            Some("/work/po/src/a.rs:12")
        );
        let file = an_entity("File", "src/chat/manager.rs", "", 0.0);
        assert_eq!(title(&file), "manager.rs");
        assert_eq!(place(&file, "").as_deref(), Some("src/chat/manager.rs"));
        assert_eq!(key(&file), "file:src/chat/manager.rs");
        assert!(holds(&file, "CHAT/") && holds(&it, "send mess") && !holds(&it, "chat"));
    }

    #[test]
    fn those_that_matter_most_come_first_in_their_group() {
        let mut far = an_entity("Function", "far", "support", 0.9);
        far.file_path = Some("src/z.rs".into());
        let mut near = an_entity("Function", "near", "core_logic", 0.1);
        (near.file_path, near.line_start) = (Some("src/a.rs".into()), Some(3));
        let mut last = near.clone();
        (last.entity_id, last.line_start) = ("last".into(), Some(90));
        last.importance_score = Some(0.8);
        let chat = an_entity("Struct", "Chat", "core_logic", 0.5);
        let all = vec![far, last, near, chat];
        let of = |by| {
            let groups = groups(all.clone(), by, "").into_iter();
            let ids = |it: Group| it.entities.into_iter().map(|it| it.entity_id);
            groups
                .map(|it| ids(it).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        assert_eq!(of(By::Role), [vec!["last", "Chat", "near"], vec!["far"]]);
        assert_eq!(
            of(By::File),
            [vec!["near", "last"], vec!["far"], vec!["Chat"]]
        );
        assert_eq!(of(By::Kind), [vec!["far", "last", "near"], vec!["Chat"]]);
    }
}
