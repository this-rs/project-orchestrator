//! `structure` of a block, as an agent writes it: all that is wrong in it is said at once.

use serde_json::{Map, Value};

use super::{As, Code, Given, Link, Thing};
use crate::paint::TONES;
use crate::Told;

const FIELDS: [&str; 6] = ["things", "links", "as", "measures", "chosen", "v"];
const OF_CODE: [&str; 4] = ["code", "as", "chosen", "v"];
const CODE: [&str; 2] = ["project", "folder"];
const THING: [&str; 8] = [
    "id", "label", "in", "size", "height", "heat", "tone", "text",
];
const LINK: [&str; 4] = ["from", "to", "weight", "flow"];
const MEASURES: [&str; 4] = ["size", "height", "heat", "weight"];
const THINGS: usize = 400;
const LINKS: usize = 600;
/// How many are in each other at most.
const DEPTH: usize = 6;
const LABEL: usize = 60;

const ALL_AS: [(&str, As); 3] = [("city", As::City), ("layers", As::Layers), ("web", As::Web)];

fn unknown(all: &Map<String, Value>, known: &[&str], at: &str, wrong: &mut Vec<String>) {
    for field in all.keys().filter(|it| !known.contains(&it.as_str())) {
        wrong.push(format!(
            "{at}: unknown field « {field} » ({})",
            known.join(", ")
        ));
    }
}

fn said<'a>(all: &'a Map<String, Value>, name: &str) -> &'a str {
    all.get(name).and_then(Value::as_str).unwrap_or("").trim()
}

fn number(
    all: &Map<String, Value>,
    name: &str,
    most: f64,
    at: &str,
    wrong: &mut Vec<String>,
) -> Option<f64> {
    let it = all.get(name)?;
    let read = it.as_f64().filter(|it| (0.0..=most).contains(it));
    if read.is_none() {
        wrong.push(format!("{at}: {name} = {it} (expected 0 to {most})"));
    }
    read
}

/// `structure` of a block.
pub(crate) fn read(title: String, caption: String, it: &Value) -> Result<Told, Vec<String>> {
    let mut wrong = Vec::new();
    let Some(all) = it.as_object() else {
        return Err(vec!["structure must be an object".into()]);
    };
    let how = all.get("as").map(|_| said(all, "as"));
    let how = how.and_then(|name| {
        let known = ALL_AS.iter().find(|it| it.0 == name);
        if known.is_none() {
            let names = ALL_AS.map(|it| it.0).join(", ");
            wrong.push(format!("as: unknown « {name} » ({names})"));
        }
        known.map(|it| it.1)
    });
    if let Some(code) = all.get("code") {
        unknown(all, &OF_CODE, "structure of code", &mut wrong);
        let code = code_of(code, &mut wrong);
        return match wrong.is_empty() {
            true => Ok(Told::Code(Box::new(Code {
                title,
                caption,
                how,
                chosen: said(all, "chosen").into(),
                ..code
            }))),
            false => Err(wrong),
        };
    }
    unknown(all, &FIELDS, "structure", &mut wrong);
    let listed = |name: &str| {
        all.get(name)
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default()
    };
    let (things, links) = (listed("things"), listed("links"));
    if !(1..=THINGS).contains(&things.len()) {
        wrong.push(format!(
            "structure.things takes 1 to {THINGS} things ({})",
            things.len()
        ));
    }
    if links.len() > LINKS {
        wrong.push(format!(
            "structure.links takes at most {LINKS} links ({})",
            links.len()
        ));
    }
    if !wrong.is_empty() {
        return Err(wrong);
    }
    let ids: Vec<&str> = things
        .iter()
        .map(|it| it.as_object().map_or("", |it| said(it, "id")))
        .collect();
    let find = |id: &str| ids.iter().position(|it| *it == id);
    let mut read = Vec::new();
    for (n, it) in things.iter().enumerate() {
        let at = format!("thing {}", n + 1);
        let Some(it) = it.as_object() else {
            wrong.push(format!("{at}: must be an object"));
            continue;
        };
        unknown(it, &THING, &at, &mut wrong);
        match ids[n] {
            "" => wrong.push(format!("{at}: needs an id")),
            id if find(id) != Some(n) => {
                wrong.push(format!("{at}: the id « {id} » is already taken"))
            }
            _ => {}
        }
        let inside = it.get("in").map(|_| said(it, "in"));
        let holder = inside.and_then(find).filter(|it| *it != n);
        if let (Some(id), None) = (inside, holder) {
            wrong.push(format!("{at}: in « {id} », which is not another thing"));
        }
        let tone = it.get("tone").map(|_| said(it, "tone"));
        let color = tone.and_then(crate::paint::tone);
        if let (Some(name), None) = (tone, color) {
            wrong.push(format!(
                "{at}: unknown tone « {name} » ({})",
                TONES.map(|it| it.0).join(", ")
            ));
        }
        let label = Some(said(it, "label"))
            .filter(|it| !it.is_empty())
            .unwrap_or(ids[n]);
        read.push(Thing {
            label: label.chars().take(LABEL).collect(),
            text: said(it, "text").chars().take(240).collect(),
            inside: holder,
            size: number(it, "size", 1e12, &at, &mut wrong),
            height: number(it, "height", 1e12, &at, &mut wrong),
            heat: number(it, "heat", 1e12, &at, &mut wrong),
            tone: color,
        });
    }
    let mut goes = Vec::new();
    for (n, it) in links.iter().enumerate() {
        let at = format!("link {}", n + 1);
        let Some(it) = it.as_object() else {
            wrong.push(format!("{at}: must be an object"));
            continue;
        };
        unknown(it, &LINK, &at, &mut wrong);
        match (find(said(it, "from")), find(said(it, "to"))) {
            (Some(from), Some(to)) if from != to => goes.push(Link {
                from,
                to,
                weight: number(it, "weight", 1e12, &at, &mut wrong).unwrap_or(1.0),
                is_flow: it.get("flow").and_then(Value::as_bool).unwrap_or(false),
            }),
            _ => wrong.push(format!(
                "{at}: from « {} » to « {} », which are not two things",
                said(it, "from"),
                said(it, "to")
            )),
        }
    }
    if !wrong.is_empty() {
        return Err(wrong);
    }
    let inside: Vec<Option<usize>> = read.iter().map(|it| it.inside).collect();
    let far = |n: usize| {
        let mut at = inside[n];
        let mut far = 1;
        while let (Some(next), true) = (at, far <= DEPTH) {
            (at, far) = (inside[next], far + 1);
        }
        far
    };
    if (0..read.len()).any(|n| far(n) > DEPTH) {
        wrong.push(format!(
            "things hold each other at most {DEPTH} deep, and none holds what holds it"
        ));
    }
    // A picture of numbers that nobody named says nothing: it only looks as if it did.
    let named = all.get("measures").and_then(Value::as_object);
    if let Some(all) = named {
        unknown(all, &MEASURES, "measures", &mut wrong);
    }
    let measures = MEASURES.map(|it| {
        named
            .map_or("", |all| said(all, it))
            .chars()
            .take(40)
            .collect::<String>()
    });
    let used = [
        things.iter().any(|it| it.get("size").is_some()),
        read.iter().any(|it| it.height.is_some()),
        read.iter().any(|it| it.heat.is_some()),
        links.iter().any(|it| it.get("weight").is_some()),
    ];
    for ((name, is_used), says) in MEASURES.iter().zip(used).zip(&measures) {
        if is_used && says.is_empty() {
            wrong.push(format!("measures.{name}: say of what it is, with its unit (« functions », « commits in 90 days »)"));
        }
    }
    let chosen = all.get("chosen").map(|_| said(all, "chosen"));
    if let (Some(id), None) = (chosen, chosen.and_then(find)) {
        wrong.push(format!("chosen: « {id} » is not a thing"));
    }
    if !wrong.is_empty() {
        return Err(wrong);
    }
    let given = Given {
        title,
        caption,
        how,
        measures,
        things: read,
        links: goes,
        chosen: chosen.and_then(find),
    };
    Ok(Told::Structure(Box::new(given.made()?)))
}

/// `code`: the project, and the folder of it that is shown.
fn code_of(it: &Value, wrong: &mut Vec<String>) -> Code {
    let Some(all) = it.as_object() else {
        wrong.push("code must be an object".into());
        return Code::default();
    };
    unknown(all, &CODE, "code", wrong);
    let project = said(all, "project");
    if project.is_empty() {
        wrong.push("code.project: the slug of the project".into());
    }
    Code {
        project: project.into(),
        folder: said(all, "folder").trim_matches('/').into(),
        ..Code::default()
    }
}
