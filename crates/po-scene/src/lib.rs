//! The 3D scenes of a conversation. An agent describes one in a few lines of JSON: stations, each with a machine or an object,
//! and what waits for what. It is checked here, laid out, and told at any moment as forms and their places, for who draws it.
//!
//! What an agent can say is what it is told (`SECTION_ISO_SCENE` of the server's prompts). A scene that is wrong is refused
//! with all that is to be corrected, and never breaks the conversation.

mod eye;
pub mod live;
mod machines;
mod meaning;
mod objects;
mod opens;
mod paint;
mod space;
mod stage;
#[cfg(feature = "still")]
pub mod still;
pub mod structure;
mod tree;

pub use eye::Picture;
pub use paint::{written, Group, Shape, BACK, ROW};
pub use stage::Look;

use serde_json::{Map, Value};

use machines::NAMES as MACHINES;
use opens::Opens;
use paint::TONES;
use structure::{Code, Structure};
use tree::Node;

/// More than this is not read.
const LONGEST: usize = 64_000;
const LABEL: usize = 60;
/// A scene that says a later one was written for another screen.
const VERSION: f64 = 1.0;
/// So many states of the same work, one after the other.
const VERSIONS: usize = 24;

const FIELDS: [&str; 19] = [
    "title",
    "caption",
    "layout",
    "stations",
    "angles",
    "home",
    "stepSeconds",
    "build",
    "ast",
    "tone",
    "label",
    "focal",
    "frame",
    "bare",
    "parts",
    "v",
    "frames",
    "frameMs",
    "kind",
];
const STATION: [&str; 5] = ["mech", "ast", "tone", "label", "after"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    /// In rows, close to each other.
    Compact,
    Ring,
    Stadium,
    Arch,
    Wings,
    Corners,
    Solo,
}

/// Each layout, and how many stations it takes.
const LAYOUTS: [(&str, Layout, usize, usize); 7] = [
    ("compact", Layout::Compact, 1, 12),
    ("ring", Layout::Ring, 3, 12),
    ("stadium", Layout::Stadium, 4, 12),
    ("arch", Layout::Arch, 3, 9),
    ("wings", Layout::Wings, 2, 10),
    ("corners", Layout::Corners, 4, 12),
    ("solo", Layout::Solo, 1, 1),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Build {
    Parallel,
    Sequential,
    /// All those that wait for nothing, then those that waited for them.
    Waves,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Stands {
    Machine(String),
    Object(Box<Node>),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Station {
    pub stands: Stands,
    pub tone: &'static str,
    pub label: String,
    pub after: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub title: String,
    /// It in words, for whoever does not see it.
    pub caption: String,
    pub(crate) stations: Vec<Station>,
    pub(crate) shape: Layout,
    pub(crate) angles: Vec<f64>,
    pub(crate) home: usize,
    pub(crate) step: f64,
    pub(crate) focal: f64,
    pub(crate) build: Build,
    /// How long it takes to be built, when it says it.
    pub(crate) lasts: Option<f64>,
    /// An object alone, without anything under it.
    pub(crate) is_bare: bool,
    /// How it asks to be looked into.
    pub(crate) opens: Opens,
}

/// One scene, or the same work at several moments: each for so many seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct Show {
    pub scenes: Vec<Scene>,
    pub each: f64,
}

/// What a block asks for.
#[derive(Debug, Clone, PartialEq)]
pub enum Told {
    Show(Show),
    /// A plan as it goes, by its id: what is seen of it comes from the server, and not from who wrote the block.
    Plan(String),
    /// What something is made of, laid out from that.
    Structure(Box<Structure>),
    /// The code of a project: what it is made of comes from the server, and not from who wrote the block.
    Code(Box<Code>),
}

/// What a colour stands for.
#[derive(Debug, Clone, PartialEq)]
pub struct Legend {
    pub label: String,
    pub color: &'static str,
}

fn text(all: &Map<String, Value>, name: &str, most: usize) -> String {
    let said = all.get(name).and_then(Value::as_str).unwrap_or("").trim();
    said.chars().take(most).collect()
}

fn between(
    all: &Map<String, Value>,
    name: &str,
    (low, high): (f64, f64),
    wrong: &mut Vec<String>,
) -> Option<f64> {
    let said = all.get(name)?;
    let read = said.as_f64().filter(|it| (low..=high).contains(it));
    if read.is_none() {
        wrong.push(format!("{name} = {said} (expected {low} to {high})"));
    }
    read
}

fn names(all: &[&str]) -> String {
    all.join(", ")
}

/// The body of a block. The problems are for who wrote it: they say what to correct.
pub fn read(source: &str) -> Result<Told, Vec<String>> {
    if source.len() > LONGEST {
        return Err(vec![format!(
            "the scene is {} characters (at most {LONGEST})",
            source.len()
        )]);
    }
    let said: Value =
        serde_json::from_str(source).map_err(|why| vec![format!("not JSON: {why}")])?;
    let Some(all) = said.as_object() else {
        return Err(vec!["the scene must be a JSON object".into()]);
    };
    if let Some(live) = all.get("live") {
        return plan(all, live).map(Told::Plan);
    }
    if let Some(it) = all.get("structure") {
        return structured(all, it);
    }
    show(all).map(Told::Show)
}

fn structured(all: &Map<String, Value>, it: &Value) -> Result<Told, Vec<String>> {
    const KNOWN: [&str; 3] = ["title", "caption", "structure"];
    let read = structure::read(text(all, "title", 120), text(all, "caption", 400), it);
    let strange = all.keys().filter(|it| !KNOWN.contains(&it.as_str()));
    let wrong: Vec<String> = strange
        .map(|field| {
            format!(
                "unknown field « {field} » next to structure ({})",
                names(&KNOWN)
            )
        })
        .collect();
    match (read, wrong.is_empty()) {
        (read, true) => read,
        (Ok(_), false) => Err(wrong),
        (Err(all), false) => Err(wrong.into_iter().chain(all).collect()),
    }
}

/// `{"live": {"plan": "<uuid>"}}`, and nothing else.
fn plan(all: &Map<String, Value>, live: &Value) -> Result<String, Vec<String>> {
    let mut wrong = Vec::new();
    for field in all.keys().filter(|it| *it != "live") {
        wrong.push(format!(
            "unknown field « {field} » next to live (a live scene is {{\"live\": {{\"plan\": \"<uuid>\"}}}} only)"
        ));
    }
    for field in live.as_object().into_iter().flat_map(|it| it.keys()) {
        if field != "plan" {
            wrong.push(format!("live: unknown field « {field} » (plan)"));
        }
    }
    let id = live.get("plan").and_then(Value::as_str).unwrap_or("");
    let is_one = id.len() == 36
        && id.char_indices().all(|(n, it)| match n {
            8 | 13 | 18 | 23 => it == '-',
            _ => it.is_ascii_hexdigit(),
        });
    if !is_one {
        wrong.push(format!("live.plan must be the uuid of a plan (« {id} »)"));
    }
    match wrong.is_empty() {
        true => Ok(id.to_lowercase()),
        false => Err(wrong),
    }
}

fn show(all: &Map<String, Value>) -> Result<Show, Vec<String>> {
    let version = all.get("v").and_then(Value::as_f64).unwrap_or(VERSION);
    if version > VERSION {
        return Err(vec![format!(
            "written for version {version}: this screen reads version {VERSION}"
        )]);
    }
    let Some(frames) = all.get("frames") else {
        return Ok(Show {
            scenes: vec![scene(all)?],
            each: 0.0,
        });
    };
    let frames = frames.as_array().map(Vec::as_slice).unwrap_or_default();
    if !(1..=VERSIONS).contains(&frames.len()) {
        return Err(vec![format!("frames takes 1 to {VERSIONS} scenes")]);
    }
    let mut scenes = Vec::new();
    for (n, it) in frames.iter().enumerate() {
        let read = it
            .as_object()
            .map_or(Err(vec!["must be an object".into()]), scene);
        let said = |all: Vec<String>| {
            all.iter()
                .map(|it| format!("frame {}: {it}", n + 1))
                .collect()
        };
        scenes.push(read.map_err(|all| -> Vec<String> { said(all) })?);
    }
    let title = text(all, "title", 120);
    for it in scenes.iter_mut().filter(|it| it.title.is_empty()) {
        it.title.clone_from(&title);
    }
    let each = all
        .get("frameMs")
        .and_then(Value::as_f64)
        .unwrap_or(6_000.0);
    Ok(Show {
        scenes,
        each: each.clamp(800.0, 120_000.0) / 1_000.0,
    })
}

fn station(
    n: usize,
    it: &Value,
    many: usize,
    is_alone: bool,
    wrong: &mut Vec<String>,
) -> Option<Station> {
    let at = format!("station {}", n + 1);
    let Some(all) = it.as_object() else {
        wrong.push(format!("{at}: must be an object"));
        return None;
    };
    for field in all.keys().filter(|it| !STATION.contains(&it.as_str())) {
        wrong.push(format!(
            "{at}: unknown field « {field} » ({})",
            names(&STATION)
        ));
    }
    let tone = match all.get("tone").map(|it| it.as_str().unwrap_or("")) {
        None => Some(TONES[n % TONES.len()].1),
        Some(name) => paint::tone(name).or_else(|| {
            wrong.push(format!(
                "{at}: unknown tone « {name} » ({})",
                names(&TONES.map(|it| it.0))
            ));
            None
        }),
    };
    if all.get("label").is_some_and(|it| !it.is_string()) {
        wrong.push(format!("{at}: label must be a text"));
    }
    let after = all.get("after");
    let read = after
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or_default();
    let known: Vec<usize> = read
        .iter()
        .filter_map(|it| Some(it.as_u64()? as usize))
        .filter(|it| *it < many && *it != n)
        .collect();
    if after.is_some_and(|it| !it.is_array()) || known.len() != read.len() {
        wrong.push(format!(
            "{at}: after takes the numbers of other stations, from 0 to {}",
            many - 1
        ));
    }
    let stands = match (all.get("mech"), all.get("ast")) {
        (Some(name), None) => {
            let name = name.as_str().unwrap_or("");
            if !MACHINES.contains(&name) {
                wrong.push(format!(
                    "{at}: unknown mech « {name} » ({})",
                    names(&MACHINES)
                ));
            }
            Some(Stands::Machine(name.to_string()))
        }
        (None, Some(it)) => match tree::read(it, is_alone) {
            Ok(it) => Some(Stands::Object(Box::new(it))),
            Err(all) => {
                wrong.extend(all.into_iter().map(|it| format!("{at}, {it}")));
                None
            }
        },
        _ => {
            wrong.push(format!("{at}: give either mech or ast"));
            None
        }
    };
    Some(Station {
        stands: stands?,
        tone: tone?,
        label: text(all, "label", LABEL),
        after: known,
    })
}

/// `parts`: the parts that are to be looked at, how far they are from each other, and where it is cut.
fn opens(all: &Map<String, Value>, stations: &[Station], wrong: &mut Vec<String>) -> Opens {
    const PARTS: [&str; 3] = ["isolate", "explode", "cutaway"];
    let mut opens = Opens::default();
    let Some(said) = all.get("parts") else {
        return opens;
    };
    let Some(said) = said.as_object() else {
        wrong.push(format!("parts must be an object ({})", names(&PARTS)));
        return opens;
    };
    for field in said.keys().filter(|it| !PARTS.contains(&it.as_str())) {
        wrong.push(format!(
            "parts: unknown field « {field} » ({})",
            names(&PARTS)
        ));
    }
    opens.apart = between(said, "explode", (0.0, 1.0), wrong).unwrap_or(0.0);
    if let Some(all) = said.get("isolate") {
        let known = match stations {
            [Station {
                stands: Stands::Object(it),
                ..
            }] => it.parts(),
            _ => Vec::new(),
        };
        for name in all.as_array().into_iter().flatten() {
            let name = name.as_str().unwrap_or("");
            match known.iter().position(|it| it == name) {
                Some(n) => opens.only.push(n),
                None => wrong.push(format!(
                    "parts.isolate: unknown part « {name} » ({})",
                    known.join(", ")
                )),
            }
        }
    }
    if let Some(cut) = said.get("cutaway") {
        let axis = cut.get("axis").and_then(Value::as_str);
        let axis = axis.and_then(|it| ["x", "y", "z"].iter().position(|name| *name == it));
        match (axis, cut.get("at").and_then(Value::as_f64)) {
            (Some(axis), Some(at)) => opens.cut = Some((axis, at, 1.0)),
            _ => wrong.push("parts.cutaway takes an axis (x, y or z) and at, a number".into()),
        }
    }
    opens
}

/// Whether one of them waits for itself, through others.
fn goes_round(stations: &[Station]) -> bool {
    let mut left: Vec<usize> = (0..stations.len()).collect();
    loop {
        let before = left.len();
        let ready = |n: &usize| !stations[*n].after.iter().any(|it| left.contains(it));
        let kept: Vec<usize> = left.iter().copied().filter(|n| !ready(n)).collect();
        left = kept;
        if left.is_empty() {
            return false;
        }
        if left.len() == before {
            return true;
        }
    }
}

fn scene(all: &Map<String, Value>) -> Result<Scene, Vec<String>> {
    let mut wrong = Vec::new();
    if all.contains_key("sdf") {
        return Err(vec![
            "sculpted objects (sdf) are not drawn here: describe it with ast".into(),
        ]);
    }
    // A tree alone is a scene of its own.
    let is_a_tree = all.contains_key("kind");
    let whole = Value::Object(all.clone());
    if !is_a_tree {
        for field in all.keys().filter(|it| !FIELDS.contains(&it.as_str())) {
            wrong.push(format!(
                "unknown field « {field} » ({})",
                names(&FIELDS[..12])
            ));
        }
    }
    let title = if is_a_tree {
        String::new()
    } else {
        text(all, "title", 120)
    };
    let alone = |tree: &Value| {
        let mut one = Map::new();
        one.insert("ast".into(), tree.clone());
        if let Some(tone) = all.get("tone").filter(|_| !is_a_tree) {
            one.insert("tone".into(), tone.clone());
        }
        let label = all
            .get("label")
            .and_then(Value::as_str)
            .filter(|_| !is_a_tree);
        one.insert("label".into(), label.unwrap_or(&title).into());
        Value::Object(one)
    };
    let given: Vec<Value> = match (all.get("stations"), all.get("ast")) {
        _ if is_a_tree => vec![alone(&whole)],
        (Some(it), None) => it.as_array().cloned().unwrap_or_default(),
        (None, Some(it)) => vec![alone(it)],
        (Some(_), Some(_)) => {
            wrong.push("give either stations (a scene) or ast (one object)".into());
            Vec::new()
        }
        (None, None) => Vec::new(),
    };
    if given.is_empty() && wrong.is_empty() {
        wrong.push("nothing to build: give stations (a scene) or ast (one object)".into());
    }
    let many = given.len();
    let is_alone = !all.contains_key("stations");
    let read = given.iter().enumerate();
    let stations: Vec<Station> = read
        .filter_map(|(n, it)| station(n, it, many, is_alone, &mut wrong))
        .collect();
    let named = all.get("layout").map(|it| it.as_str().unwrap_or(""));
    let shape = match named {
        None if many <= 1 => Layout::Solo,
        None => Layout::Compact,
        Some(name) => match LAYOUTS.iter().find(|it| it.0 == name) {
            Some((_, shape, least, most)) => {
                if !(*least..=*most).contains(&many) {
                    wrong.push(format!(
                        "{many} stations on {name}: it takes {least} to {most}"
                    ));
                }
                *shape
            }
            None => {
                wrong.push(format!(
                    "unknown layout « {name} » ({})",
                    names(&LAYOUTS.map(|it| it.0))
                ));
                Layout::Compact
            }
        },
    };
    let most = LAYOUTS[0].3;
    if named.is_none() && many > most {
        wrong.push(format!("{many} stations (at most {most})"));
    }
    if stations.len() == many && goes_round(&stations) {
        wrong.push("after: a station waits for itself, through others".into());
    }
    let angles = all.get("angles").and_then(Value::as_array);
    let angles: Vec<f64> = angles
        .into_iter()
        .flatten()
        .filter_map(Value::as_f64)
        .collect();
    if all.contains_key("angles") && (shape != Layout::Ring || angles.len() != many) {
        wrong.push("angles: for a ring only, one for each station".into());
    }
    let home = between(
        all,
        "home",
        (0.0, many.saturating_sub(1) as f64),
        &mut wrong,
    );
    let step = between(all, "stepSeconds", (0.6, 10.0), &mut wrong);
    let focal = between(all, "focal", (0.0, 0.25), &mut wrong);
    let build = all.get("build").and_then(Value::as_object);
    let mode = build
        .and_then(|it| it.get("mode"))
        .map(|it| it.as_str().unwrap_or(""));
    let mode = match mode {
        None => Build::Waves,
        Some("parallel") => Build::Parallel,
        Some("sequential") => Build::Sequential,
        Some("waves") => Build::Waves,
        Some(other) => {
            wrong.push(format!(
                "unknown build.mode « {other} » (parallel, sequential, waves)"
            ));
            Build::Waves
        }
    };
    let lasts = build.and_then(|it| it.get("durationMs")?.as_f64());
    let opens = opens(all, &stations, &mut wrong);
    if !wrong.is_empty() {
        return Err(wrong);
    }
    let labels: Vec<&str> = stations
        .iter()
        .map(|it| &*it.label)
        .filter(|it| !it.is_empty())
        .collect();
    let mut caption = text(all, "caption", 400);
    if caption.is_empty() || is_a_tree {
        let labels = labels.join(" → ");
        let said = [&*title, &*labels].into_iter().filter(|it| !it.is_empty());
        let mut said: Vec<&str> = said.collect();
        said.dedup();
        caption = said.join(" — ");
    }
    Ok(Scene {
        title,
        caption,
        shape,
        angles,
        home: home.unwrap_or(0.0) as usize,
        step: step.unwrap_or(2.4),
        focal: focal.unwrap_or(0.0),
        build: mode,
        lasts: lasts.map(|it| (it / 1_000.0).clamp(0.5, 20.0)),
        is_bare: all.get("bare").and_then(Value::as_bool).unwrap_or_default()
            && shape == Layout::Solo,
        opens,
        stations,
    })
}

impl Scene {
    pub fn legend(&self) -> Vec<Legend> {
        let named = self
            .stations
            .iter()
            .filter(|it| !it.label.is_empty() && it.label != self.title);
        named
            .map(|it| Legend {
                label: it.label.clone(),
                color: it.tone,
            })
            .collect()
    }

    /// What one can look at alone: the parts of an object, when it is all that there is.
    pub fn parts(&self) -> Vec<String> {
        match self.stations.as_slice() {
            [Station {
                stands: Stands::Object(it),
                ..
            }] => it.parts(),
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is not a plan.
    pub(crate) fn shown(source: &str) -> Result<Show, Vec<String>> {
        read(source).map(|it| match it {
            Told::Show(it) => it,
            other => panic!("not a scene: {other:?}"),
        })
    }

    /// The one that an agent is shown (`SECTION_ISO_SCENE`).
    pub(crate) const TOLD: &str = r#"{"title":"Release","stations":[
 {"mech":"dependency-graph","tone":"violet","label":"Plan"},
 {"mech":"parallel-lanes","tone":"sky","label":"Build","after":[0]},
 {"ast":{"kind":"use","ref":"flag"},"tone":"green","label":"Ship","after":[1]}],
"build":{"mode":"sequential"}}"#;

    #[test]
    fn what_an_agent_is_shown_is_read() {
        let show = shown(TOLD).unwrap();
        let scene = &show.scenes[0];
        assert_eq!((scene.stations.len(), scene.build), (3, Build::Sequential));
        assert_eq!(scene.caption, "Release — Plan → Build → Ship");
        assert_eq!(scene.legend().len(), 3);
        // Two for whoever sees no colours are two colours.
        assert_ne!(scene.legend()[0].color, scene.legend()[1].color);
    }

    #[test]
    fn a_wrong_scene_says_all_that_is_to_be_corrected() {
        let wrong = |it: &str| shown(it).unwrap_err().join(" / ");
        assert!(wrong("{").contains("not JSON"));
        assert!(wrong("[]").contains("must be a JSON object"));
        assert!(wrong("{}").contains("nothing to build"));
        assert!(wrong(r#"{"v":2,"ast":{}}"#).contains("version 2"));
        let all = wrong(
            r#"{"warp":1,"layout":"cube","focal":3,"build":{"mode":"fast"},"stations":[
                {"mech":"engine"},{"mech":"drawers","ast":{"kind":"sphere","r":1}},{"mech":"drawers","after":[7],"tone":"pink","size":2}]}"#,
        );
        for said in [
            "« warp »",
            "« cube »",
            "focal = 3",
            "« fast »",
            "« engine »",
            "either mech or ast",
            "from 0 to 2",
            "« pink »",
            "« size »",
        ] {
            assert!(all.contains(said), "{said} in {all}");
        }
        assert!(wrong(
            r#"{"stations":[{"mech":"drawers","after":[1]},{"mech":"drawers","after":[0]}]}"#
        )
        .contains("waits for itself"));
        assert!(
            wrong(r#"{"layout":"arch","stations":[{"mech":"drawers"}]}"#)
                .contains("it takes 3 to 9")
        );
        let many = format!(
            r#"{{"stations":[{}]}}"#,
            vec![r#"{"mech":"drawers"}"#; 13].join(",")
        );
        assert!(wrong(&many).contains("at most 12"));
        assert!(wrong(&" ".repeat(LONGEST + 1)).contains("at most"));
    }

    #[test]
    fn an_object_alone_is_a_scene() {
        for it in [
            r#"{"title":"Serveur","ast":{"kind":"use","ref":"server"}}"#,
            r#"{"kind":"group","children":[{"kind":"sphere","r":1,"name":"tête"},{"kind":"puck","r":1,"h":1}]}"#,
        ] {
            assert_eq!(shown(it).unwrap().scenes[0].shape, Layout::Solo);
        }
        let parts = shown(
            r#"{"kind":"group","children":[{"kind":"sphere","r":1,"name":"tête"},{"kind":"puck","r":1,"h":1}]}"#,
        );
        assert_eq!(parts.unwrap().scenes[0].parts(), ["tête", "puck 2"]);
    }

    #[test]
    fn the_same_work_at_several_moments_is_several_scenes() {
        let show = shown(r#"{"title":"Un","frameMs":100,"frames":[{"ast":{"kind":"sphere","r":1}},{"ast":{"kind":"sphere","r":2}}]}"#).unwrap();
        assert_eq!((show.scenes.len(), show.each), (2, 0.8));
        assert_eq!(show.scenes[1].title, "Un");
        assert!(
            read(r#"{"frames":[{"ast":{"kind":"sphere","r":99}}]}"#).unwrap_err()[0]
                .starts_with("frame 1: station 1")
        );
    }

    #[test]
    fn a_plan_is_named_by_its_id_and_nothing_else_is_said_of_it() {
        let id = "0a1B2c3d-0000-4000-8000-00000000000F";
        let said = format!(r#"{{"live":{{"plan":"{id}"}}}}"#);
        assert_eq!(read(&said), Ok(Told::Plan(id.to_lowercase())));
        for (wrong, says) in [
            (r#"{"live":{"plan":"12"}}"#, "uuid"),
            (r#"{"live":true}"#, "uuid"),
            (&*said.replace("}}", "},\"title\":\"x\"}"), "title"),
            (&*said.replace("}}", ",\"task\":1}}"), "task"),
        ] {
            let all = read(wrong).unwrap_err().join(" / ");
            assert!(all.contains(says), "{all}");
        }
    }
}
