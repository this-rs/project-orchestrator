//! What something is really made of: its things, what holds what, what goes to what, and how much there is of each. Nothing
//! stands for something else: a size, a height and a warmth are measures, and the scene says of what.

mod lay;
#[cfg(test)]
mod tests;

use serde_json::{Map, Value};

use self::lay::{Asked, Room};
use crate::eye::{Eye, Picture};
use crate::paint::{plain, Look as Matter, Paint, Piece, GHOST, TONES};
use crate::space::{add, between, ease, long, span, sub, times, Frame, Solid, V3};
use crate::stage::{Flat, Look};

const FIELDS: [&str; 5] = ["things", "links", "as", "measures", "v"];
const THING: [&str; 8] = [
    "id", "label", "in", "size", "height", "heat", "tone", "text",
];
const LINK: [&str; 4] = ["from", "to", "weight", "flow"];
const MEASURES: [&str; 3] = ["size", "height", "heat"];
const THINGS: usize = 400;
const LINKS: usize = 600;
const DEPTH: usize = 6;
const LABEL: usize = 60;

/// From little to much: one colour, which comes out of the dark.
const HEATS: [&str; 7] = [
    "#33343f", "#4d3f3c", "#6f4c33", "#975c2b", "#bf7024", "#e28a2a", "#fcb64f",
];
/// What is of no group, when there are more groups than colours.
const OTHER: &str = "#7f88a8";
/// What is not looked at.
const DIM: &str = "#262a38";
/// What a city stands on.
const BOARD: V3 = [12.6, 8.6, 0.2];
const GROUND: [&str; 3] = ["#1f2433", "#2a3044", "#363d55"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum As {
    /// What holds others is the ground under them; a size is a surface, a height is a height.
    City,
    /// What comes from others is after them.
    Layers,
    /// What is linked is near.
    Web,
}

const ALL_AS: [(&str, As); 3] = [("city", As::City), ("layers", As::Layers), ("web", As::Web)];

#[derive(Debug, Clone, PartialEq)]
struct Thing {
    label: String,
    /// What is said of it when it is chosen.
    text: String,
    inside: Option<usize>,
    size: f64,
    height: Option<f64>,
    heat: Option<f64>,
    tone: Option<&'static str>,
}

#[derive(Debug, Clone, PartialEq)]
struct Link {
    from: usize,
    to: usize,
    weight: f64,
    is_flow: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Structure {
    pub title: String,
    pub caption: String,
    pub how: As,
    things: Vec<Thing>,
    links: Vec<Link>,
    /// Of what each measure is.
    measures: [String; 3],
    rooms: Vec<Room>,
    colors: Vec<&'static str>,
}

/// A name over a thing: where it is in the picture, from the left and from the top, 1 being all of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Note {
    pub at: Flat,
    pub text: String,
    /// It is of something that holds others.
    pub is_ground: bool,
}

/// What is known of a thing.
#[derive(Debug, Clone, PartialEq)]
pub struct About {
    pub label: String,
    pub text: String,
    /// The names of those that hold it, the nearest first.
    pub inside: Vec<String>,
    /// Each measure that was said of it, and of what it is.
    pub measures: Vec<(String, f64)>,
    pub from: Vec<usize>,
    pub to: Vec<usize>,
}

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
pub(crate) fn read(title: String, caption: String, it: &Value) -> Result<Structure, Vec<String>> {
    let mut wrong = Vec::new();
    let Some(all) = it.as_object() else {
        return Err(vec!["structure must be an object".into()]);
    };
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
            size: number(it, "size", 1e12, &at, &mut wrong).unwrap_or(0.0),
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
    ];
    for ((name, is_used), says) in MEASURES.iter().zip(used).zip(&measures) {
        if is_used && says.is_empty() {
            wrong.push(format!("measures.{name}: say of what it is, with its unit (« functions », « commits in 90 days »)"));
        }
    }
    let pairs: Vec<(usize, usize)> = goes.iter().map(|it| (it.from, it.to)).collect();
    let ranks = lay::ranks(read.len(), &pairs);
    let how = match all.get("as").map(|_| said(all, "as")) {
        None if !pairs.is_empty() && ranks.is_some() => As::Layers,
        None if !pairs.is_empty() && !used[1] => As::Web,
        None => As::City,
        Some(name) => match ALL_AS.iter().find(|it| it.0 == name) {
            Some(it) => it.1,
            None => {
                wrong.push(format!(
                    "as: unknown « {name} » ({})",
                    ALL_AS.map(|it| it.0).join(", ")
                ));
                As::City
            }
        },
    };
    if how == As::Layers && ranks.is_none() {
        wrong.push(
            "as layers: some of the links go round, so that nothing comes first (web shows them)"
                .into(),
        );
    }
    if !wrong.is_empty() {
        return Err(wrong);
    }
    let highest = read
        .iter()
        .filter_map(|it| it.height)
        .fold(0.0, f64::max)
        .max(1e-12);
    let size: Vec<f64> = read
        .iter()
        .map(|it| if used[0] { it.size } else { 1.0 })
        .collect();
    let high: Vec<Option<f64>> = read
        .iter()
        .map(|it| it.height.map(|it| it / highest))
        .collect();
    let asked = Asked {
        inside: &inside,
        size: &size,
        high: &high,
        links: &pairs,
    };
    let rooms = match how {
        As::City => lay::city(&asked),
        As::Layers => lay::layers(&asked, &ranks.unwrap_or_default()),
        As::Web => lay::web(&asked),
    };
    let colors = colors(&read);
    Ok(Structure {
        title,
        caption,
        how,
        things: read,
        links: goes,
        measures,
        rooms,
        colors,
    })
}

/// By how much, when that is what it says; or by which of the first ones holds each.
fn colors(things: &[Thing]) -> Vec<&'static str> {
    let hottest = things.iter().filter_map(|it| it.heat).fold(0.0, f64::max);
    let is_warm = things.iter().any(|it| it.heat.is_some());
    let first = |mut n: usize| {
        while let Some(next) = things[n].inside {
            n = next;
        }
        n
    };
    let holds = |n: usize| things.iter().any(|it| it.inside == Some(n));
    let mut groups: Vec<usize> = Vec::new();
    for n in 0..things.len() {
        let first = first(n);
        if holds(first) && !groups.contains(&first) {
            groups.push(first);
        }
    }
    let one = |(n, it): (usize, &Thing)| match (it.heat, it.tone) {
        (Some(heat), _) => {
            let at = heat / hottest.max(1e-12) * (HEATS.len() - 1) as f64;
            HEATS[at.round() as usize]
        }
        (None, Some(tone)) => tone,
        (None, None) if is_warm => HEATS[0],
        (None, None) => {
            let group = groups.iter().position(|it| *it == first(n));
            // Nobody holds anything: they are all the same.
            group.map_or("#818cf8", |it| TONES.get(it).map_or(OTHER, |it| it.1))
        }
    };
    things.iter().enumerate().map(one).collect()
}

/// A name as it is written on the picture.
fn shortened(name: &str) -> String {
    const MOST: usize = 22;
    match name.chars().count() > MOST {
        true => name.chars().take(MOST - 1).chain(['…']).collect(),
        false => name.into(),
    }
}

/// To the left, away, up: as the pieces are.
fn there([right, away, up]: V3) -> V3 {
    [-right, away, up]
}

impl Structure {
    fn holds(&self, n: usize) -> bool {
        self.things.iter().any(|it| it.inside == Some(n))
    }

    fn deep(&self, mut n: usize) -> usize {
        let mut deep = 0;
        while let Some(next) = self.things[n].inside {
            (n, deep) = (next, deep + 1);
        }
        deep
    }

    fn is_within(&self, mut n: usize, of: usize) -> bool {
        while let Some(next) = self.things[n].inside {
            if next == of {
                return true;
            }
            n = next;
        }
        false
    }

    /// Whether it is seen when another one is chosen: that one, what it holds, what holds it, and what they are linked to.
    fn goes_with(&self, n: usize, chosen: usize) -> bool {
        let of = |it: usize| it == chosen || self.is_within(it, chosen);
        of(n)
            || self.is_within(chosen, n)
            || self
                .links
                .iter()
                .any(|it| (it.from == n && of(it.to)) || (it.to == n && of(it.from)))
    }

    /// How far it is built: what holds others first, and from the left to the right.
    fn built(&self, n: usize, seconds: f64) -> f64 {
        let [right, ..] = self.rooms[n].middle();
        let begins = 0.35 * self.deep(n) as f64 + 0.5 * span(right, -8.0, 8.0);
        ease(span(seconds, begins, begins + 0.7))
    }

    /// The way of a link, as short pieces: over what it passes, or bent from one sheet to the next.
    fn way(&self, it: &Link) -> Vec<V3> {
        let (a, b) = (&self.rooms[it.from], &self.rooms[it.to]);
        let parts = if self.links.len() > 160 { 6 } else { 12 };
        let (from, to, lean): (V3, V3, V3) = match self.how {
            As::City => {
                let (from, to) = (a.top(), b.top());
                let far = long(sub(from, to));
                (from, to, [0.0, 0.0, 0.8 + 0.45 * far])
            }
            As::Layers => {
                let (mut from, mut to) = (a.middle(), b.middle());
                (from[0], to[0]) = (from[0] + a.size[0] / 2.0, to[0] - b.size[0] / 2.0);
                (from, to, [0.5 * (to[0] - from[0]).abs(), 0.0, 0.0])
            }
            As::Web => return vec![a.middle(), b.middle()],
        };
        // A curve that leaves and comes along `lean`.
        let second = add(from, lean);
        let third = match self.how {
            As::City => add(to, lean),
            _ => sub(to, lean),
        };
        let at = |t: f64| {
            let u = 1.0 - t;
            let parts = [
                (from, u * u * u),
                (second, 3.0 * u * u * t),
                (third, 3.0 * u * t * t),
                (to, t * t * t),
            ];
            parts
                .into_iter()
                .fold([0.0; 3], |sum, (v, by)| add(sum, times(v, by)))
        };
        (0..=parts)
            .map(|n| at(f64::from(n) / f64::from(parts)))
            .collect()
    }

    fn pieces(&self, look: &Look) -> Vec<Piece> {
        let chosen = look.only.filter(|it| *it < self.things.len());
        let seconds = if look.is_still { 1e6 } else { look.seconds };
        let mut p = Paint::new();
        if self.how == As::City {
            let ground = Solid::Block(BOARD);
            p.put(
                ground,
                Frame {
                    at: [0.0, 0.0, -0.1],
                    ..Frame::HERE
                },
                plain("#171b27"),
            );
        }
        for (n, room) in self.rooms.iter().enumerate() {
            let built = self.built(n, seconds);
            if built < 0.02 {
                continue;
            }
            let is_seen = chosen.is_none_or(|it| self.goes_with(n, it));
            let is_ground = self.how == As::City && self.holds(n);
            let mut look = match is_ground {
                true => plain(GROUND[self.deep(n).min(GROUND.len() - 1)]),
                false => plain(self.colors[n]),
            };
            if !is_seen && !is_ground {
                look = if self.how == As::City {
                    plain(DIM)
                } else {
                    GHOST
                };
            }
            if chosen == Some(n) {
                look = look.glows(0.55);
            }
            let mut size = room.size;
            let mut middle = room.middle();
            if self.how == As::City {
                size[2] *= built;
                middle[2] = room.at[2] + size[2] / 2.0;
            } else {
                size = times(size, built);
            }
            let solid = match self.how {
                As::Web => Solid::Ball(size[0] / 2.0),
                _ => Solid::Block(size),
            };
            p.put(
                solid,
                Frame {
                    at: there(middle),
                    ..Frame::HERE
                },
                look,
            );
        }
        self.sent(&mut p, chosen, seconds, look);
        p.pieces
    }

    fn sent(&self, p: &mut Paint, chosen: Option<usize>, seconds: f64, look: &Look) {
        let most = self.links.iter().map(|it| it.weight).fold(1e-12, f64::max);
        for (n, it) in self.links.iter().enumerate() {
            let built = self
                .built(it.from, seconds - 0.7)
                .min(self.built(it.to, seconds - 0.7));
            let is_seen = chosen.is_none_or(|chosen| self.is_of(it, chosen));
            // In a city, all the links at once hide it: they are seen when they are few, or when one asks for them.
            let is_quiet =
                self.how == As::City && self.links.len() > 40 && chosen.is_none() && !it.is_flow;
            if built < 0.02 || !is_seen || is_quiet {
                continue;
            }
            let way: Vec<V3> = self.way(it).into_iter().map(there).collect();
            let r = 0.012 + 0.03 * (it.weight / most).sqrt();
            let color = if self.how == As::City {
                "#c9cfdf"
            } else {
                self.colors[it.from]
            };
            let matter: Matter = plain(color).glows(if chosen.is_some() { 0.6 } else { 0.25 });
            let parts = way.len() - 1;
            for (k, two) in way.windows(2).enumerate() {
                if (k as f64) < built * parts as f64 {
                    p.tube(&Frame::HERE, two[0], two[1], r, matter);
                }
            }
            // Which way it goes: something that goes there, or a point at its end when nothing moves.
            let is_moving = !look.is_still && (it.is_flow || chosen.is_some());
            let t = if is_moving {
                (seconds * 0.34 + n as f64 * 0.37).fract()
            } else {
                0.86
            };
            if is_moving || self.how != As::City {
                let at = t * parts as f64;
                let k = (at as usize).min(parts - 1);
                let at = between(way[k], way[k + 1], at - k as f64);
                p.ball(&Frame::HERE, at, r + 0.05, plain(color).glows(0.9));
            }
        }
    }

    fn eye(&self, look: &Look) -> Eye {
        let board = (self.how == As::City).then_some(Room {
            at: [-BOARD[0] / 2.0, -BOARD[1] / 2.0, -BOARD[2]],
            size: BOARD,
        });
        let corners = self.rooms.iter().chain(&board).flat_map(|it| {
            (0..8).map(|n| {
                let end = |k: usize| it.at[k] + if n >> k & 1 == 0 { 0.0 } else { it.size[k] };
                there([end(0), end(1), end(2)])
            })
        });
        // Sheets are seen from their side, and a city from above.
        let [around, over] = match self.how {
            As::City => [0.0, 0.12],
            As::Layers => [0.1, -0.22],
            As::Web => [0.0, -0.2],
        };
        let from = Look {
            around: look.around + around,
            over: look.over + over,
            ..*look
        };
        Eye::around(&corners.collect::<Vec<_>>(), &from)
    }

    /// All of it at a moment.
    pub fn at(&self, look: &Look) -> Picture {
        self.eye(look).picture(&self.pieces(look), look)
    }

    /// Whether something moves in it: until it is built, and then what goes along its links.
    pub fn moves(&self, look: &Look) -> bool {
        const BUILT: f64 = 4.5;
        let goes = |it: &Link| it.is_flow || look.only.is_some_and(|n| self.is_of(it, n));
        !look.is_still && (look.seconds < BUILT || self.links.iter().any(goes))
    }

    /// It goes to this one, or comes from it, or from what it holds.
    fn is_of(&self, it: &Link, n: usize) -> bool {
        [it.from, it.to]
            .iter()
            .any(|it| *it == n || self.is_within(*it, n))
    }

    /// The names that there is room for in a picture of `wide` points: those that hold others first, then the biggest.
    pub fn notes(&self, look: &Look, wide: f64) -> Vec<Note> {
        const LETTER: f64 = 6.4;
        const LINE: f64 = 17.0;
        let eye = self.eye(look);
        let high = wide / look.aspect.max(0.1);
        let chosen = look.only.filter(|it| *it < self.things.len());
        let mut all: Vec<usize> = (0..self.things.len())
            .filter(|n| chosen.is_none_or(|it| self.goes_with(*n, it)))
            .collect();
        let weighs = |n: usize| self.rooms[n].size.iter().product::<f64>();
        all.sort_by(|a, b| {
            let rank = |n: usize| {
                (
                    chosen != Some(n),
                    if self.holds(n) {
                        self.deep(n)
                    } else {
                        usize::MAX
                    },
                )
            };
            rank(*a)
                .cmp(&rank(*b))
                .then(weighs(*b).total_cmp(&weighs(*a)))
                .then(a.cmp(b))
        });
        let mut taken: Vec<[f64; 4]> = Vec::new();
        let mut notes = Vec::new();
        let most = if wide < 520.0 { 16 } else { 34 };
        for n in all {
            let room = &self.rooms[n];
            let is_ground = self.holds(n) && self.how == As::City;
            let [right, away, up] = room.middle();
            let below = [right, away, room.at[2]];
            // On its edge, on our side; or over it, and where another name is there, under it or on it.
            let places = match (is_ground, self.how) {
                (true, _) => vec![([right, room.at[1] + 0.08, room.at[2] + room.size[2]], 0.0)],
                (false, As::City) => vec![(room.top(), -9.0)],
                (false, _) => vec![(room.top(), -9.0), (below, 10.0), ([right, away, up], 0.0)],
            };
            let text = shortened(&self.things[n].label);
            // Letters of some languages are twice as wide.
            let letters = |it: char| if it < '\u{2e80}' { 1.0 } else { 2.0 };
            let half = (text.chars().map(letters).sum::<f64>() * LETTER + 10.0) / 2.0;
            // One that is on the side of the picture is brought into it.
            let within = |it: f64, half: f64, all: f64| match all > 2.0 * half + 4.0 {
                true => it.clamp(half + 2.0, all - half - 2.0),
                false => all / 2.0,
            };
            let free = |(place, over): &(V3, f64)| {
                let [x, y] = eye.place(there(*place), look.aspect);
                if !(0.0..=1.0).contains(&x) || !(0.0..=1.0).contains(&y) {
                    return None;
                }
                let (px, py) = (
                    within(x * wide, half, wide),
                    within(y * high + over, LINE / 2.0, high),
                );
                let own = [px - half, py - LINE / 2.0, px + half, py + LINE / 2.0];
                let meets = |it: &[f64; 4]| {
                    own[0] < it[2] && own[2] > it[0] && own[1] < it[3] && own[3] > it[1]
                };
                (!taken.iter().any(meets)).then_some(([px / wide, py / high], own))
            };
            let Some((at, own)) = places.iter().find_map(free) else {
                continue;
            };
            taken.push(own);
            notes.push(Note {
                at,
                text,
                is_ground: self.holds(n),
            });
            if notes.len() == most {
                break;
            }
        }
        notes
    }

    /// The thing that is there in the picture, the nearest one to us.
    pub fn under(&self, look: &Look, at: Flat) -> Option<usize> {
        let eye = self.eye(look);
        let (from, way) = eye.ray(at, look.aspect);
        let mut best: Option<(f64, usize)> = None;
        for (n, room) in self.rooms.iter().enumerate() {
            let low = there(room.at);
            let low = [low[0] - room.size[0], low[1], low[2]];
            let (mut enters, mut leaves) = (f64::MIN, f64::MAX);
            for k in 0..3 {
                let (a, b) = (
                    (low[k] - from[k]) / way[k],
                    (low[k] + room.size[k] - from[k]) / way[k],
                );
                enters = enters.max(a.min(b));
                leaves = leaves.min(a.max(b));
            }
            if enters <= leaves && best.is_none_or(|it| enters < it.0) {
                best = Some((enters, n));
            }
        }
        best.map(|it| it.1)
    }

    pub fn about(&self, n: usize) -> Option<About> {
        let it = self.things.get(n)?;
        let mut inside = Vec::new();
        let mut at = it.inside;
        while let Some(next) = at {
            inside.push(self.things[next].label.clone());
            at = self.things[next].inside;
        }
        let size = (!self.holds(n) && !self.measures[0].is_empty()).then_some(it.size);
        let measures = [size, it.height, it.heat].into_iter().zip(&self.measures);
        Some(About {
            label: it.label.clone(),
            text: it.text.clone(),
            inside,
            measures: measures
                .filter_map(|(it, of)| Some((of.clone(), it?)))
                .collect(),
            from: self
                .links
                .iter()
                .filter(|it| it.to == n)
                .map(|it| it.from)
                .collect(),
            to: self
                .links
                .iter()
                .filter(|it| it.from == n)
                .map(|it| it.to)
                .collect(),
        })
    }

    /// The name of each, in the order that they were said, after the names of those that hold it.
    pub fn names(&self) -> Vec<String> {
        let whole = |n: usize| {
            let mut name = self.things[n].label.clone();
            let mut at = self.things[n].inside;
            while let Some(next) = at {
                name = format!("{} / {name}", self.things[next].label);
                at = self.things[next].inside;
            }
            name
        };
        (0..self.things.len()).map(whole).collect()
    }

    pub fn name(&self, n: usize) -> &str {
        self.things.get(n).map_or("", |it| &it.label)
    }

    /// How much there is where it is the warmest.
    pub fn hottest(&self) -> Option<f64> {
        self.things.iter().filter_map(|it| it.heat).reduce(f64::max)
    }

    /// Of what are its surface or its volume, its height, and its warmth; nothing for one that is not said.
    pub fn measures(&self) -> [&str; 3] {
        [0, 1, 2].map(|n| &*self.measures[n])
    }
}

/// From little to much.
pub fn heats() -> [&'static str; 7] {
    HEATS
}
