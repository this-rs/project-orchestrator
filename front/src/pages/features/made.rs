//! A feature as something that one goes round: its files as grounds and what is written in them, or what calls what.

use std::collections::HashMap;

use po_contract::features::{EntitySeen, FeatureGraphWhole};
use po_scene::structure::{As, Given, Link, Structure, Thing};

use super::said::{Kind, Role, file, sentence, title, within};
use crate::ui::words;

/// More things than this are no picture: those that matter least are left out.
const MOST: usize = 240;

/// How a feature is looked at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seen {
    /// Where it is written.
    Written,
    /// What goes to what.
    Linked,
}

/// What each measure is called.
pub struct Words {
    /// How much a thing matters, when the code was analysed.
    pub importance: String,
    /// Else, how many others it is linked to.
    pub links: String,
    /// Where the code of the project is.
    pub root: String,
}

/// The scene, and what each of its things is.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub structure: Structure,
    /// By its place on the scene, its place among the entities. None: a file that is no part of the feature, under those that are.
    pub entities: Vec<Option<usize>>,
    /// How many entities are not there.
    pub left_out: usize,
}

impl Scene {
    /// Where an entity is on it.
    pub fn place(&self, entity: usize) -> Option<usize> {
        self.entities.iter().position(|it| *it == Some(entity))
    }
}

/// The relations between the entities, by their places: one of each, and none of something to itself.
fn links(it: &FeatureGraphWhole) -> Vec<(usize, usize)> {
    let known = it.entities.iter().enumerate();
    let known: HashMap<(Kind, &str), usize> = known
        .map(|(n, it)| ((Kind::of(&it.entity_type), &*it.entity_id), n))
        .collect();
    let end = |kind: &str, id: &str| known.get(&(Kind::of(kind), id)).copied();
    let link = |it: &po_contract::features::RelationSeen| {
        let from = end(&it.source_type, &it.source_id)?;
        let to = end(&it.target_type, &it.target_id)?;
        (from != to).then_some((from, to))
    };
    let mut links: Vec<_> = it.relations.iter().filter_map(link).collect();
    links.sort_unstable();
    links.dedup();
    links
}

/// Nothing: there is nothing to go round.
pub fn scene(it: &FeatureGraphWhole, seen: Seen, words: &Words) -> Option<Scene> {
    let links = links(it);
    let mut much = vec![0.0; it.entities.len()];
    let is_analysed = it.entities.iter().any(|it| it.importance_score.is_some());
    match is_analysed {
        true => {
            for (much, it) in much.iter_mut().zip(&it.entities) {
                *much = it.importance_score.unwrap_or(0.0);
            }
        }
        false => {
            for (from, to) in &links {
                much[*from] += 1.0;
                much[*to] += 1.0;
            }
        }
    }
    let is_file = |it: &EntitySeen| Kind::of(&it.entity_type) == Kind::File;
    // A file calls nothing: where only that is seen, it stays out, unless there are only files.
    let has_symbols = it.entities.iter().any(|it| !is_file(it));
    let is_seen = |it: &EntitySeen| seen == Seen::Written || !has_symbols || !is_file(it);
    let mut kept: Vec<usize> = (0..it.entities.len())
        .filter(|n| is_seen(&it.entities[*n]))
        .collect();
    let all = kept.len();
    let role = |n: usize| Role::of(it.entities[n].role.as_deref());
    // Where it begins is always there.
    kept.sort_by(|a, b| {
        let first = |n: usize| role(n) != Role::EntryPoint;
        (first(*a).cmp(&first(*b)))
            .then(much[*b].total_cmp(&much[*a]))
            .then(a.cmp(b))
    });
    kept.truncate(MOST);
    kept.sort_unstable();
    let left_out = all - kept.len();
    if kept.is_empty() {
        return None;
    }

    let mut entities: Vec<Option<usize>> = kept.iter().copied().map(Some).collect();
    let mut things: Vec<Thing> = kept
        .iter()
        .map(|n| {
            let entity = &it.entities[*n];
            Thing {
                label: title(entity),
                text: sentence(entity).unwrap_or_default(),
                tone: Some(role(*n).color()),
                ..Thing::default()
            }
        })
        .collect();
    let places: HashMap<usize, usize> = kept.iter().enumerate().map(|(at, n)| (*n, at)).collect();
    match seen {
        Seen::Written => {
            let files = kept.iter().filter(|n| is_file(&it.entities[**n]));
            let mut grounds: HashMap<&str, usize> = files
                .map(|n| (&*it.entities[*n].entity_id, places[n]))
                .collect();
            for (at, n) in kept.iter().enumerate() {
                let entity = &it.entities[*n];
                things[at].height = Some(much[*n]);
                let Some(path) = file(entity).filter(|_| !is_file(entity)) else {
                    continue;
                };
                let ground = *grounds.entry(path).or_insert_with(|| {
                    things.push(Thing {
                        label: words::last_of(path).to_string(),
                        text: within(path, &words.root).to_string(),
                        ..Thing::default()
                    });
                    entities.push(None);
                    things.len() - 1
                });
                things[at].inside = Some(ground);
            }
        }
        Seen::Linked => {
            for (at, n) in kept.iter().enumerate() {
                things[at].size = Some(much[*n]);
            }
        }
    }
    let link = |(from, to): &(usize, usize)| {
        Some(Link {
            from: *places.get(from)?,
            to: *places.get(to)?,
            weight: 1.0,
            is_flow: false,
        })
    };
    let links: Vec<Link> = links.iter().filter_map(link).collect();
    let measure = match is_analysed {
        true => words.importance.clone(),
        false => words.links.clone(),
    };
    let given = |how| Given {
        title: it.graph.heading.name.clone(),
        caption: String::new(),
        how: Some(how),
        measures: match seen {
            Seen::Written => [String::new(), measure.clone(), String::new(), String::new()],
            Seen::Linked => [measure.clone(), String::new(), String::new(), String::new()],
        },
        things: things.clone(),
        links: links.clone(),
        chosen: None,
    };
    let structure = match seen {
        Seen::Written => given(As::City).made(),
        // What calls something that calls it has no first one: what is linked is near, then.
        Seen::Linked => given(As::Layers).made().or_else(|_| given(As::Web).made()),
    };
    Some(Scene {
        structure: structure.ok()?,
        entities,
        left_out,
    })
}

#[cfg(test)]
mod tests {
    use super::super::said::tests::an_entity;
    use super::*;
    use po_contract::features::RelationSeen;
    use serde_json::json;
    use uuid::Uuid;

    fn feature(entities: Vec<EntitySeen>, calls: &[(&str, &str)]) -> FeatureGraphWhole {
        let mut whole: FeatureGraphWhole = serde_json::from_value(json!({
            "id": Uuid::from_u128(1), "project_id": Uuid::from_u128(2), "name": "chat",
            "created_at": "2026-12-01T00:00:00Z",
        }))
        .unwrap();
        whole.entities = entities;
        let call = |(from, to): &(&str, &str)| RelationSeen {
            source_type: "Function".into(),
            source_id: from.to_string(),
            target_type: "function".into(),
            target_id: to.to_string(),
            relation_type: "CALLS".into(),
        };
        whole.relations = calls.iter().map(call).collect();
        whole
    }

    fn written(name: &str, path: &str, much: f64) -> EntitySeen {
        let mut it = an_entity("Function", name, "core_logic", much);
        it.file_path = Some(path.into());
        it
    }

    fn words() -> Words {
        Words {
            importance: "importance".into(),
            links: "links".into(),
            root: String::new(),
        }
    }

    #[test]
    fn what_is_written_in_a_file_stands_on_it() {
        let file = an_entity("File", "src/a.rs", "support", 0.1);
        let all = vec![
            written("first", "src/a.rs", 0.2),
            file,
            written("second", "src/b.rs", 0.9),
        ];
        let it = scene(&feature(all, &[]), Seen::Written, &words()).unwrap();
        // `b.rs` is no part of the feature, and is there for what is written in it.
        assert_eq!(it.entities, [Some(0), Some(1), Some(2), None]);
        assert_eq!(it.structure.about(0).unwrap().inside, ["a.rs"]);
        assert_eq!(it.structure.about(2).unwrap().inside, ["b.rs"]);
        assert_eq!(it.place(1), Some(1));
        assert_eq!(it.structure.how, As::City);
    }

    #[test]
    fn what_calls_comes_before_what_it_calls_unless_it_goes_round() {
        let all = || vec![written("a", "x.rs", 0.1), written("b", "x.rs", 0.2)];
        let one_way = scene(
            &feature(all(), &[("a", "b"), ("a", "b")]),
            Seen::Linked,
            &words(),
        );
        let one_way = one_way.unwrap().structure;
        assert_eq!(one_way.how, As::Layers);
        assert_eq!(one_way.about(0).unwrap().to, [(1, 1.0)]);
        let round = feature(all(), &[("a", "b"), ("b", "a"), ("a", "a")]);
        let round = scene(&round, Seen::Linked, &words()).unwrap();
        assert_eq!(round.structure.how, As::Web);
    }

    #[test]
    fn a_file_calls_nothing_and_is_seen_when_there_is_nothing_else() {
        let file = || an_entity("File", "x.rs", "support", 0.1);
        let both = feature(vec![file(), written("a", "x.rs", 0.1)], &[]);
        let both = scene(&both, Seen::Linked, &words()).unwrap();
        assert_eq!(both.entities, [Some(1)]);
        let alone = scene(&feature(vec![file()], &[]), Seen::Linked, &words()).unwrap();
        assert_eq!(alone.entities, [Some(0)]);
        assert!(scene(&feature(vec![], &[]), Seen::Written, &words()).is_none());
    }

    #[test]
    fn those_that_matter_least_are_left_out_and_where_it_begins_never_is() {
        let name = |n: usize| format!("f{n}");
        let mut all: Vec<_> = (0..MOST + 5)
            .map(|n| written(&name(n), "x.rs", n as f64))
            .collect();
        all[0].role = Some("entry_point".into());
        let it = scene(&feature(all, &[]), Seen::Linked, &words()).unwrap();
        assert_eq!((it.left_out, it.entities.len()), (5, MOST));
        assert_eq!(it.place(0), Some(0));
        assert_eq!(it.place(1), None);
        assert_eq!(it.place(MOST + 4), Some(MOST - 1));
    }

    #[test]
    fn code_that_was_not_analysed_is_measured_by_its_links() {
        let mut all = vec![written("a", "x.rs", 0.0), written("b", "x.rs", 0.0)];
        for it in &mut all {
            it.importance_score = None;
        }
        let it = scene(&feature(all, &[("a", "b")]), Seen::Linked, &words()).unwrap();
        let measures = it.structure.about(0).unwrap().measures;
        assert_eq!(measures, [("links".to_string(), 1.0)]);
    }
}
