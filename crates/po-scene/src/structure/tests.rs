use serde_json::{json, Value};

use super::*;
use crate::Told;

fn made(structure: &Value) -> Structure {
    match read("T".into(), String::new(), structure) {
        Ok(Told::Structure(it)) => *it,
        other => panic!("{other:?}"),
    }
}

fn wrong(structure: &Value) -> String {
    match read(String::new(), String::new(), structure) {
        Ok(_) => String::new(),
        Err(all) => all.join("\n"),
    }
}

/// Two folders, one of which holds another one.
fn folders() -> Value {
    json!({
        "measures": {"size": "lines", "height": "commits"},
        "things": [
            {"id": "chat"}, {"id": "neo4j"},
            {"id": "tools", "in": "chat"},
            {"id": "manager", "in": "chat", "size": 900, "height": 30},
            {"id": "types", "in": "chat", "size": 300, "height": 3},
            {"id": "search", "in": "tools", "size": 200, "height": 1},
            {"id": "files", "in": "tools", "size": 100, "height": 9},
            {"id": "client", "in": "neo4j", "size": 600, "height": 12}
        ]
    })
}

fn chain(as_what: &str) -> Value {
    json!({"as": as_what, "things": [{"id": "a"}, {"id": "b"}, {"id": "c"}, {"id": "d"}],
        "links": [{"from": "a", "to": "b"}, {"from": "a", "to": "c"}, {"from": "b", "to": "d"}, {"from": "c", "to": "d"}]})
}

fn ends(room: &Room) -> [[f64; 2]; 3] {
    [0, 1, 2].map(|k| [room.at[k], room.at[k] + room.size[k]])
}

#[test]
fn a_city_holds_what_its_things_hold_and_says_how_big_they_are() {
    let it = made(&folders());
    assert_eq!(it.how, As::City);
    let flat = |n: usize| it.rooms[n].size[0] * it.rooms[n].size[1];
    // The gaps between them are taken from each.
    let ratio = flat(3) / flat(4);
    assert!((2.4..3.8).contains(&ratio), "900 lines for 300: {ratio}");
    for n in 0..it.things.len() {
        let own = ends(&it.rooms[n]);
        if let Some(holder) = it.things[n].inside {
            let holder = ends(&it.rooms[holder]);
            for k in 0..2 {
                assert!(
                    own[k][0] >= holder[k][0] && own[k][1] <= holder[k][1],
                    "{n}"
                );
            }
        }
        for other in 0..n {
            if it.things[n].inside == it.things[other].inside {
                let other = ends(&it.rooms[other]);
                let meet = |k: usize| own[k][0] < other[k][1] && own[k][1] > other[k][0];
                assert!(!(meet(0) && meet(1)), "{n} is on another one");
            }
        }
    }
    let high = |n: usize| it.rooms[n].size[2];
    assert!(high(3) > high(7) && high(7) > high(6) && high(6) > high(5));
}

#[test]
fn what_comes_from_another_one_is_after_it() {
    let it = made(&chain("layers"));
    for link in &it.links {
        let (from, to) = (ends(&it.rooms[link.from]), ends(&it.rooms[link.to]));
        assert!(from[0][1] < to[0][0]);
    }
}

#[test]
fn in_a_web_nothing_is_on_something_else_and_what_is_linked_is_nearer() {
    let things: Vec<Value> = (0..40).map(|n| json!({"id": n.to_string()})).collect();
    let links: Vec<Value> = (0..40)
        .map(|n| json!({"from": n.to_string(), "to": ((n / 8) * 8 + (n + 1) % 8).to_string()}))
        .collect();
    let it = made(&json!({"things": things, "links": links}));
    assert_eq!(it.how, As::Web);
    let far = |a: usize, b: usize| long(sub(it.rooms[a].middle(), it.rooms[b].middle()));
    let mut all = Vec::new();
    for a in 0..40 {
        for b in 0..a {
            assert!(far(a, b) > (it.rooms[a].size[0] + it.rooms[b].size[0]) / 2.0);
            all.push(far(a, b));
        }
    }
    let mean = |all: Vec<f64>| all.iter().sum::<f64>() / all.len() as f64;
    let linked = it.links.iter().map(|it| far(it.from, it.to)).collect();
    assert!(mean(linked) * 1.8 < mean(all));
}

#[test]
fn it_is_laid_out_from_what_it_is_when_nobody_says_how() {
    let mut chain = chain("web");
    chain.as_object_mut().map(|it| it.remove("as"));
    assert_eq!(made(&chain).how, As::Layers);
    chain["links"]
        .as_array_mut()
        .map(|it| it.push(json!({"from": "d", "to": "a"})))
        .unwrap();
    assert_eq!(made(&chain).how, As::Web);
    assert!(
        wrong(&json!({"as": "layers", "things": chain["things"], "links": chain["links"]}))
            .contains("go round")
    );
    assert_eq!(made(&folders()).how, As::City);
}

#[test]
fn what_is_wrong_is_said_and_nothing_is_guessed() {
    let one = |thing: Value| json!({"things": [{"id": "a"}, thing]});
    let has = |it: &Value, says: &str| assert!(wrong(it).contains(says), "{says}: {}", wrong(it));
    has(
        &one(json!({"id": "b", "size": 3})),
        "measures.size: say of what it is",
    );
    has(
        &one(json!({"id": "b", "heat": 3})),
        "measures.heat: say of what it is",
    );
    has(
        &json!({"things": [{"id": "a"}, {"id": "b"}], "links": [{"from": "a", "to": "b", "weight": 2}]}),
        "measures.weight: say of what it is",
    );
    has(
        &json!({"things": [{"id": "a"}], "chosen": "z"}),
        "chosen: « z » is not a thing",
    );
    has(
        &one(json!({"id": "b", "in": "z"})),
        "in « z », which is not another thing",
    );
    has(
        &one(json!({"id": "b", "in": "b"})),
        "in « b », which is not another thing",
    );
    has(&one(json!({"id": "a"})), "the id « a » is already taken");
    has(&one(json!({"label": "b"})), "needs an id");
    has(
        &one(json!({"id": "b", "tone": "beige"})),
        "unknown tone « beige »",
    );
    has(
        &one(json!({"id": "b", "mech": "engine"})),
        "unknown field « mech »",
    );
    has(&one(json!({"id": "b", "size": -1})), "size = -1");
    has(&json!({"things": []}), "1 to 400 things (0)");
    has(
        &json!({"things": [{"id": "a"}], "as": "tower"}),
        "unknown « tower »",
    );
    has(
        &json!({"things": [{"id": "a"}], "links": [{"from": "a", "to": "b"}]}),
        "from « a » to « b »",
    );
    has(
        &json!({"things": [{"id": "a", "in": "b"}, {"id": "b", "in": "a"}]}),
        "none holds what holds it",
    );
}

#[test]
fn all_of_it_is_seen_from_everywhere_and_in_any_picture() {
    for it in [
        made(&folders()),
        made(&chain("layers")),
        made(&chain("web")),
    ] {
        for (n, aspect) in [0.6, 1.0, 1.6, 2.6].into_iter().enumerate() {
            for around in 0..8 {
                let look = Look {
                    around: f64::from(around) * 0.8,
                    over: 0.3 * n as f64 - 0.4,
                    aspect,
                    is_still: true,
                    ..Look::default()
                };
                let eye = it.eye(&look);
                for room in &it.rooms {
                    for corner in 0..8 {
                        let end = |k: usize| ends(room)[k][corner >> k & 1];
                        let [x, y] = eye.place(there([end(0), end(1), end(2)]), aspect);
                        assert!(
                            (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y),
                            "{x} {y}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn what_one_touches_is_what_is_seen_there() {
    let it = made(&folders());
    // From above, nothing hides anything.
    let look = Look {
        over: 0.89,
        aspect: 1.5,
        is_still: true,
        ..Look::default()
    };
    for n in [3, 4, 5, 6, 7] {
        let at = it.eye(&look).place(there(it.rooms[n].top()), look.aspect);
        assert_eq!(it.under(&look, at), Some(n));
    }
    let closer = Look {
        closer: 3.0,
        aside: [0.2, -0.1],
        ..look
    };
    let at = it
        .eye(&closer)
        .place(there(it.rooms[3].top()), closer.aspect);
    assert_eq!(it.under(&closer, at), Some(3));
    assert_eq!(it.under(&look, [0.001, 0.001]), None);
}

#[test]
fn names_do_not_hide_each_other() {
    let it = made(&folders());
    for wide in [330.0, 900.0] {
        let look = Look {
            aspect: wide / 240.0,
            is_still: true,
            ..Look::default()
        };
        let notes = it.notes(&look, wide);
        assert!(notes.len() >= 5 && notes[0].is_ground, "{notes:?}");
        for (n, a) in notes.iter().enumerate() {
            for b in &notes[..n] {
                let x = (a.at[0] - b.at[0]).abs() * wide;
                let y = (a.at[1] - b.at[1]).abs() * 240.0;
                let letters = (a.text.len() + b.text.len()) as f64 / 2.0;
                assert!(y >= 16.9 || x >= letters * 6.4, "{a:?} {b:?}");
            }
        }
    }
}

/// They were in the air while what they name was not there yet.
#[test]
fn a_name_comes_with_what_it_names_and_goes_up_with_it() {
    let it = made(&folders());
    let at = |seconds: f64| Look {
        seconds,
        aspect: 900.0 / 240.0,
        ..Look::default()
    };
    let named = |seconds: f64| it.notes(&at(seconds), 900.0);
    assert!(named(0.0).is_empty(), "{:?}", named(0.0));
    let last = named(60.0);
    for tenth in 0..40 {
        for note in named(f64::from(tenth) / 10.0) {
            let n = it.things.iter().position(|it| it.label == note.text);
            let there_now = it.built(n.unwrap(), f64::from(tenth) / 10.0);
            assert!(there_now > 0.1, "{note:?} at {tenth}");
            let end = last.iter().find(|it| it.text == note.text).unwrap();
            // Up is towards the top of the picture.
            assert!(note.at[1] >= end.at[1] - 1e-9 && (note.at[0] - end.at[0]).abs() < 0.02);
        }
    }
    assert!(named(0.6).len() < last.len());
}

#[test]
fn it_says_what_is_known_of_a_thing_and_with_what_it_goes() {
    let mut all = folders();
    all["links"] = json!([{"from": "manager", "to": "client"}, {"from": "types", "to": "client"}]);
    let it = made(
        &json!({"as": "city", "measures": all["measures"], "things": all["things"], "links": all["links"]}),
    );
    let known = it.about(6).unwrap();
    assert_eq!(known.inside, ["tools", "chat"]);
    assert_eq!(
        known.measures,
        [("lines".into(), 100.0), ("commits".into(), 9.0)]
    );
    assert_eq!(it.about(7).unwrap().from, [(3, 1.0), (4, 1.0)]);
    assert_eq!(it.about(0).unwrap().to, [(7, 2.0)]);
    // Of what holds others, nothing was measured.
    assert!(it.about(0).unwrap().measures.is_empty());
    assert_eq!(it.names()[6], "chat / tools / files");
    // Chosen, a folder shows where what it holds goes, and nothing of the rest.
    let seen = |n: usize| {
        let lit = it.lit(Some(n));
        (0..8).filter(|it| lit[*it]).collect::<Vec<_>>()
    };
    assert_eq!(seen(0), [0, 2, 3, 4, 5, 6, 7]);
    assert_eq!(seen(7), [1, 3, 4, 7]);
}

#[test]
fn nothing_moves_once_it_is_built_but_what_goes_along_its_links() {
    let mut it = chain("layers");
    let look = Look {
        seconds: 9.0,
        ..Look::default()
    };
    assert!(!made(&it).moves(&look));
    assert!(made(&it).moves(&Look {
        seconds: 1.0,
        ..look
    }));
    assert!(made(&it).moves(&Look {
        only: Some(0),
        ..look
    }));
    it["links"][0]["flow"] = json!(true);
    assert!(made(&it).moves(&look));
    assert!(!made(&it).moves(&Look {
        is_still: true,
        ..look
    }));
}

#[test]
fn the_biggest_ones_are_drawn_in_a_few_groups_and_always_the_same_way() {
    let things: Vec<Value> = (0..400)
        .map(|n| json!({"id": n.to_string(), "size": n % 37}))
        .collect();
    let links: Vec<Value> = (0..600)
        .map(|n| json!({"from": (n % 400).to_string(), "to": ((n * 7 + 1) % 400).to_string()}))
        .filter(|it| it["from"] != it["to"])
        .collect();
    let all = json!({"as": "web", "measures": {"size": "x"}, "things": things, "links": links});
    let (one, two) = (made(&all), made(&all));
    assert_eq!(one, two);
    let look = Look {
        is_still: true,
        ..Look::default()
    };
    assert!(one.at(&look).groups.len() <= 4);
}

#[test]
fn a_folder_that_goes_everywhere_goes_to_folders_and_not_to_each_file() {
    let mut things = vec![json!({"id": "a"}), json!({"id": "b"}), json!({"id": "c"})];
    let mut links = Vec::new();
    for n in 0..20 {
        for folder in ["a", "b", "c"] {
            things.push(json!({"id": format!("{folder}{n}"), "in": folder, "size": 1}));
        }
        links.push(json!({"from": format!("a{n}"), "to": format!("b{n}"), "weight": 2}));
        links.push(json!({"from": format!("c{n}"), "to": "a0"}));
        links.push(json!({"from": format!("a{n}"), "to": format!("a{}", (n + 1) % 20)}));
    }
    let it = made(
        &json!({"measures": {"size": "lines", "weight": "imports"}, "things": things, "links": links}),
    );
    assert_eq!(it.how, As::City);
    let shown: Vec<_> = it
        .shown(Some(0))
        .iter()
        .map(|it| (it.from, it.to, it.weight))
        .collect();
    assert_eq!(shown, [(0, 1, 40.0), (2, 0, 20.0)]);
    let known = it.about(0).unwrap();
    assert_eq!((known.to, known.from), (vec![(1, 40.0)], vec![(2, 20.0)]));
    // One of its files goes to one file, and that is what is said.
    assert_eq!(it.about(6).unwrap().to, [(7, 2.0), (9, 1.0)]);
    // Nothing is chosen: there are too many of them for a city.
    assert!(it.shown(None).is_empty());
    // An end is over what stands there, and not in it.
    assert!(it.roof(0)[2] > it.rooms[0].top()[2]);
}

#[test]
fn the_code_of_a_project_is_only_named() {
    let read = |it: Value| read("T".into(), String::new(), &it);
    let it = read(
        json!({"code": {"project": "po", "folder": "/src/chat/"}, "chosen": "src/chat/a.rs", "as": "web"}),
    );
    let code = Code {
        title: "T".into(),
        project: "po".into(),
        folder: "src/chat".into(),
        how: Some(As::Web),
        chosen: "src/chat/a.rs".into(),
        ..Code::default()
    };
    assert_eq!(it, Ok(Told::Code(Box::new(code))));
    let wrong = |it: Value| read(it).unwrap_err().join("; ");
    assert!(wrong(json!({"code": {}})).contains("code.project"));
    assert!(wrong(json!({"code": "po"})).contains("must be an object"));
    assert!(wrong(json!({"code": {"project": "po", "depth": 3}})).contains("depth"));
    assert!(wrong(json!({"code": {"project": "po"}, "things": []})).contains("things"));
}

#[test]
fn a_colour_says_of_which_group_it_is_even_when_one_holds_almost_all() {
    let one = |id: &str, inside: &str, size: usize| match inside {
        "" => json!({"id": id, "size": size}),
        _ => json!({"id": id, "in": inside, "size": size}),
    };
    let it = made(&json!({"measures": {"size": "lines"}, "things": [
        {"id": "src"}, {"id": "docs"}, {"id": "chat", "in": "src"}, {"id": "api", "in": "src"},
        one("a", "chat", 60), one("b", "chat", 30), one("c", "api", 40), one("d", "src", 5), one("e", "docs", 8), one("f", "", 1)
    ]}));
    let color = |id: usize| it.colors[id];
    assert_eq!(color(4), color(5));
    let all: std::collections::HashSet<_> = [4, 6, 7, 8, 9].map(color).into();
    assert_eq!(all.len(), 5, "chat, api, src, docs, and what is in none");
    // The biggest one has the first colour, and those of nothing are all the same.
    assert_eq!(color(4), TONES[0].1);
    let flat = made(&json!({"things": [{"id": "a"}, {"id": "b"}]}));
    assert_eq!(flat.colors[0], flat.colors[1]);
}
