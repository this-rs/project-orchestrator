//! An object that a scene describes as a tree: forms, groups of them, and objects that are already made. It is read, and what
//! is wrong with it is said; then it is put where it is asked, and moves as it says.

use std::collections::HashMap;
use std::f64::consts::TAU;

use serde_json::{Map, Value};

use crate::objects;
use crate::paint::{matter, plain, tone, Look, Paint, MATTERS, TONES};
use crate::space::{
    add, ease, round_x, round_y, round_z, then, turn_of, Frame, Solid, M3, STRAIGHT, V3,
};

const DEEPEST: usize = 8;
const FORMS: usize = 160;
/// One object that is all of the scene can have more.
const FORMS_ALONE: usize = 2_400;
const SIZES: (f64, f64) = (0.01, 6.0);
const PLACES: usize = 128;

const KINDS: &str =
    "slab, puck, sphere, tube, ring, cone, lathe, prism, capsule, repeat, torus, group, use";
const MOTIONS: &str = "spin, bob, slide, pulse, orbit, path";
const COMMON: [&str; 9] = [
    "kind", "name", "at", "rot", "mat", "tone", "glow", "motion", "detail",
];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Colour {
    Named(Look),
    /// That of the station.
    Accent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Goes {
    Spin,
    Bob,
    Slide,
    Pulse,
    Orbit,
    Path,
}

#[derive(Debug, Clone, PartialEq)]
struct Motion {
    goes: Goes,
    axis: usize,
    amount: Option<f64>,
    period: f64,
    phase: f64,
    /// When its station is the one that works, and not all the time.
    in_turn: bool,
    points: Vec<V3>,
}

#[derive(Debug, Clone, PartialEq)]
enum Is {
    /// Some forms are said from their base, and are around their middle: that is how far it is.
    Form(Solid, V3),
    Tube(V3, f64),
    Group(Vec<Node>, HashMap<String, V3>),
    Use(String, Option<String>, f64),
    Repeat(Box<Node>, Vec<V3>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub name: String,
    at: V3,
    turn: M3,
    colour: Colour,
    glows: bool,
    motions: Vec<Motion>,
    is: Is,
}

/// Reads a tree, and says all that is wrong with it.
struct Reader {
    wrong: Vec<String>,
    forms: usize,
}

impl Reader {
    fn number(
        &mut self,
        at: &str,
        all: &Map<String, Value>,
        name: &str,
        (low, high): (f64, f64),
    ) -> f64 {
        let it = all.get(name).and_then(Value::as_f64);
        match it.filter(|it| (low..=high).contains(it)) {
            Some(it) => it,
            None => {
                let is = all
                    .get(name)
                    .map_or("nothing".to_string(), Value::to_string);
                self.wrong
                    .push(format!("{at}: {name} = {is} (expected {low} to {high})"));
                low
            }
        }
    }

    fn may(
        &mut self,
        at: &str,
        all: &Map<String, Value>,
        name: &str,
        bounds: (f64, f64),
    ) -> Option<f64> {
        all.get(name)?;
        Some(self.number(at, all, name, bounds))
    }

    fn vector(&mut self, at: &str, name: &str, it: &Value, (low, high): (f64, f64)) -> V3 {
        let all = it.as_array().map(Vec::as_slice).unwrap_or_default();
        let read: Vec<f64> = all.iter().filter_map(Value::as_f64).collect();
        match read[..] {
            [x, y, z] if all.len() == 3 && read.iter().all(|it| (low..=high).contains(it)) => {
                [x, y, z]
            }
            _ => {
                self.wrong.push(format!(
                    "{at}: {name} must be [x, y, z] within {low} and {high}"
                ));
                [low.max(0.0); 3]
            }
        }
    }

    fn outline(
        &mut self,
        at: &str,
        name: &str,
        it: Option<&Value>,
        (least, most): (usize, usize),
    ) -> Vec<[f64; 2]> {
        let all = it
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let point = |it: &Value| {
            let it = it.as_array().filter(|it| it.len() == 2)?;
            let two = [it[0].as_f64()?, it[1].as_f64()?];
            two.iter().all(|it| it.abs() <= SIZES.1).then_some(two)
        };
        let read: Vec<[f64; 2]> = all.iter().filter_map(point).collect();
        if read.len() != all.len() || !(least..=most).contains(&read.len()) {
            self.wrong.push(format!(
                "{at}: {name} takes {least} to {most} points [a, b] within ±6"
            ));
            return Vec::new();
        }
        read
    }

    fn motion(&mut self, at: &str, it: &Value) -> Option<Motion> {
        let Some(all) = it.as_object() else {
            self.wrong.push(format!("{at}: motion must be an object"));
            return None;
        };
        let kind = all.get("kind").and_then(Value::as_str).unwrap_or("");
        let goes = match kind {
            "spin" => Goes::Spin,
            "bob" => Goes::Bob,
            "slide" => Goes::Slide,
            "pulse" => Goes::Pulse,
            "orbit" => Goes::Orbit,
            "path" => Goes::Path,
            other => {
                self.wrong
                    .push(format!("{at}: unknown motion « {other} » ({MOTIONS})"));
                return None;
            }
        };
        let period = self.may(at, all, "period", (1.0, 12.0)).unwrap_or(1.0);
        if period.fract() != 0.0 {
            self.wrong.push(format!(
                "{at}: period {period} (a whole number, from 1 to 12)"
            ));
        }
        let when = all.get("when").map(|it| it.as_str().unwrap_or(""));
        if when.is_some_and(|it| !["idle", "gesture"].contains(&it)) {
            self.wrong.push(format!("{at}: when is idle or gesture"));
        }
        let points = all.get("points").and_then(Value::as_array);
        let points: Vec<V3> = points
            .map(Vec::as_slice)
            .unwrap_or_default()
            .iter()
            .map(|it| self.vector(at, "points", it, (-20.0, 20.0)))
            .collect();
        if goes == Goes::Path && !(2..=12).contains(&points.len()) {
            self.wrong.push(format!("{at}: path takes 2 to 12 points"));
            return None;
        }
        let axis = all.get("axis").and_then(Value::as_str);
        Some(Motion {
            goes,
            axis: match (axis, goes) {
                (Some("x"), _) | (None, Goes::Slide) => 0,
                (Some("y"), _) => 1,
                _ => 2,
            },
            amount: self.may(at, all, "amount", (-720.0, 720.0)),
            period,
            phase: self.may(at, all, "phase", (-100.0, 100.0)).unwrap_or(0.0),
            in_turn: when == Some("gesture"),
            points,
        })
    }

    fn node(
        &mut self,
        it: &Value,
        at: &str,
        name: String,
        depth: usize,
        sockets: &[String],
    ) -> Option<Node> {
        let all = it.as_object();
        let kind = all.and_then(|it| it.get("kind")?.as_str()).unwrap_or("");
        let own: &[&str] = match kind {
            "slab" => &["size", "bevel"],
            "puck" => &["r", "h", "bevel"],
            "sphere" => &["r"],
            "tube" => &["to", "r"],
            "ring" => &["r", "w", "h"],
            "cone" => &["r", "h", "top"],
            "lathe" => &["profile", "seg"],
            "prism" => &["profile", "depth", "holes"],
            "capsule" => &["r", "h", "seg"],
            "repeat" => &["shape", "positions"],
            "torus" => &["r", "t", "seg"],
            "group" => &["children", "sockets"],
            "use" => &["ref", "attach", "scale"],
            other => {
                self.wrong
                    .push(format!("{at}: unknown kind « {other} » ({KINDS})"));
                return None;
            }
        };
        let all = all?;
        if depth > DEEPEST {
            self.wrong
                .push(format!("{at}: too deep (at most {DEEPEST} levels)"));
            return None;
        }
        for field in all.keys() {
            if !COMMON.contains(&field.as_str()) && !own.contains(&field.as_str()) {
                self.wrong.push(format!(
                    "{at}: unknown field « {field} » on a {kind} ({})",
                    own.join(", ")
                ));
            }
        }
        let from = all
            .get("at")
            .map(|it| self.vector(at, "at", it, (-20.0, 20.0)));
        let from = from.unwrap_or_default();
        let turn = all
            .get("rot")
            .map(|it| self.vector(at, "rot", it, (-360.0, 360.0)));
        let colour = self.colour(at, all);
        let motions = match all.get("motion") {
            None => Vec::new(),
            Some(Value::Array(all)) => all.iter().filter_map(|it| self.motion(at, it)).collect(),
            Some(it) => self.motion(at, it).into_iter().collect(),
        };
        let is = self.is(kind, all, at, from, depth, sockets)?;
        Some(Node {
            name: all
                .get("name")
                .and_then(Value::as_str)
                .map_or(name, str::to_string),
            at: from,
            turn: turn.map_or(STRAIGHT, turn_of),
            colour,
            glows: all.get("glow").and_then(Value::as_bool).unwrap_or_default(),
            motions,
            is,
        })
    }

    fn colour(&mut self, at: &str, all: &Map<String, Value>) -> Colour {
        let said = |name: &str| all.get(name).map(|it| it.as_str().unwrap_or(""));
        let named = |all: &[&str]| all.join(", ");
        if let Some(name) = said("tone") {
            if name == "accent" {
                return Colour::Accent;
            }
            match tone(name) {
                Some(it) => return Colour::Named(plain(it)),
                None => {
                    let known = named(&TONES.map(|it| it.0));
                    self.wrong
                        .push(format!("{at}: unknown tone « {name} » (accent, {known})"));
                }
            }
        }
        if let Some(name) = said("mat") {
            if MATTERS.iter().all(|it| it.0 != name) {
                let known = named(&MATTERS.map(|it| it.0));
                self.wrong
                    .push(format!("{at}: unknown mat « {name} » ({known})"));
            }
            return Colour::Named(matter(name));
        }
        Colour::Named(matter("porcelain"))
    }

    fn is(
        &mut self,
        kind: &str,
        all: &Map<String, Value>,
        at: &str,
        from: V3,
        depth: usize,
        sockets: &[String],
    ) -> Option<Is> {
        if !["group", "use"].contains(&kind) {
            self.forms += 1;
        }
        let round = |r: f64| ((r * 26.0) as usize).clamp(16, 48);
        let up = |high: f64| [0.0, 0.0, high / 2.0];
        Some(match kind {
            "slab" => {
                let size = all.get("size").cloned().unwrap_or_default();
                let size = self.vector(at, "size", &size, SIZES);
                Is::Form(Solid::Block(size), up(size[2]))
            }
            "puck" => {
                let (r, h) = (
                    self.number(at, all, "r", SIZES),
                    self.number(at, all, "h", SIZES),
                );
                Is::Form(Solid::Rod(r, h), up(h))
            }
            "sphere" => Is::Form(Solid::Ball(self.number(at, all, "r", SIZES)), [0.0; 3]),
            "capsule" => {
                let (r, h) = (
                    self.number(at, all, "r", SIZES),
                    self.number(at, all, "h", SIZES),
                );
                // As high as it says, its round ends too.
                let body = (h - 2.0 * r).max(0.02);
                Is::Form(Solid::Pill(r, body), [0.0, 0.0, body / 2.0 + r])
            }
            "tube" => {
                let to = all.get("to").cloned().unwrap_or_default();
                let to = self.vector(at, "to", &to, (-20.0, 20.0));
                Is::Tube(
                    crate::space::sub(to, from),
                    self.number(at, all, "r", SIZES),
                )
            }
            "ring" => {
                let r = self.number(at, all, "r", SIZES);
                let wide = self.may(at, all, "w", SIZES).unwrap_or(0.08).min(r * 0.98);
                let high = self.may(at, all, "h", SIZES).unwrap_or(0.04);
                let (a, b) = (r - wide, r);
                let outline = vec![[a, 0.0], [b, 0.0], [b, high], [a, high], [a, 0.0]];
                Is::Form(Solid::Turned(outline, round(r)), [0.0; 3])
            }
            "cone" => {
                let (r, h) = (
                    self.number(at, all, "r", SIZES),
                    self.number(at, all, "h", SIZES),
                );
                let top = self.may(at, all, "top", (0.0, SIZES.1)).unwrap_or(0.0);
                let outline = vec![[0.0, 0.0], [r, 0.0], [top, h], [0.0, h]];
                Is::Form(Solid::Turned(outline, round(r)), [0.0; 3])
            }
            "lathe" => {
                let outline = self.outline(at, "profile", all.get("profile"), (2, 12));
                if outline.iter().any(|it| it[0] < 0.0) {
                    self.wrong
                        .push(format!("{at}: a profile is [r, z], and r is never under 0"));
                }
                let sides = self.may(at, all, "seg", (3.0, 48.0)).unwrap_or(24.0);
                Is::Form(Solid::Turned(closed(outline), sides as usize), [0.0; 3])
            }
            "torus" => {
                let (r, t) = (
                    self.number(at, all, "r", SIZES),
                    self.number(at, all, "t", SIZES),
                );
                let sides = self.may(at, all, "seg", (3.0, 48.0)).unwrap_or(24.0);
                Is::Form(Solid::Torus(r, t, sides as usize), [0.0; 3])
            }
            "prism" => {
                let outline = self.outline(at, "profile", all.get("profile"), (3, 32));
                let holes = all.get("holes").and_then(Value::as_array);
                let holes = holes.map(Vec::as_slice).unwrap_or_default();
                if holes.len() > 1 {
                    self.wrong
                        .push(format!("{at}: a prism has one hole at most"));
                }
                let hole = holes.first();
                let hole = hole.map(|it| self.outline(at, "holes", Some(it), (3, 32)));
                let high = self.number(at, all, "depth", SIZES);
                Is::Form(
                    Solid::Pushed(outline, hole.unwrap_or_default(), high),
                    [0.0; 3],
                )
            }
            "repeat" => {
                let shape = all.get("shape").cloned().unwrap_or_default();
                let shape = self.node(
                    &shape,
                    &format!("{at} > shape"),
                    String::new(),
                    depth + 1,
                    sockets,
                )?;
                let places = all.get("positions").and_then(Value::as_array);
                let places = places.map(Vec::as_slice).unwrap_or_default();
                if !(1..=PLACES).contains(&places.len()) {
                    self.wrong
                        .push(format!("{at}: repeat takes 1 to {PLACES} positions"));
                }
                let places = places.iter().take(PLACES);
                let places = places.map(|it| self.vector(at, "positions", it, (-20.0, 20.0)));
                Is::Repeat(Box::new(shape), places.collect())
            }
            "group" => {
                let own = all.get("sockets").and_then(Value::as_object);
                let own: HashMap<String, V3> = own
                    .into_iter()
                    .flatten()
                    .map(|(name, it)| (name.clone(), self.vector(at, "sockets", it, (-20.0, 20.0))))
                    .collect();
                let known: Vec<String> = sockets.iter().chain(own.keys()).cloned().collect();
                let children = all.get("children").and_then(Value::as_array);
                let children = children.map(Vec::as_slice).unwrap_or_default();
                if children.is_empty() {
                    self.wrong
                        .push(format!("{at}: a group has at least one child"));
                }
                let read = children.iter().enumerate().filter_map(|(n, it)| {
                    let kind = it.get("kind").and_then(Value::as_str).unwrap_or("?");
                    let name = it.get("name").and_then(Value::as_str);
                    let name = name.map_or(format!("{kind} {}", n + 1), str::to_string);
                    self.node(it, &format!("{at}/{name}"), name, depth + 1, &known)
                });
                Is::Group(read.collect(), own)
            }
            _ => {
                let name = all.get("ref").and_then(Value::as_str).unwrap_or("");
                if objects::of(name).is_none() {
                    let known = objects::NAMES.join(", ");
                    self.wrong
                        .push(format!("{at}: unknown object « {name} » ({known})"));
                }
                let attach = all
                    .get("attach")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                if let Some(it) = attach.as_ref().filter(|it| !sockets.contains(it)) {
                    self.wrong
                        .push(format!("{at}: no group over it has a socket « {it} »"));
                }
                let scale = self.may(at, all, "scale", (0.1, 4.0)).unwrap_or(1.0);
                Is::Use(name.to_string(), attach, scale)
            }
        })
    }
}

/// An outline that is open at its ends is closed there: what turns is full.
fn closed(mut outline: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    if let (Some(first), Some(last)) = (outline.first().copied(), outline.last().copied()) {
        if first[0] > 1e-6 && first != last {
            outline.insert(0, [0.0, first[1]]);
        }
        if last[0] > 1e-6 && first != last {
            outline.push([0.0, last[1]]);
        }
    }
    outline
}

/// The tree, or all that is to be corrected in it. `alone`: it is all of the scene.
pub fn read(it: &Value, alone: bool) -> Result<Node, Vec<String>> {
    let mut reader = Reader {
        wrong: Vec::new(),
        forms: 0,
    };
    let node = reader.node(it, "tree", String::new(), 0, &[]);
    let most = if alone { FORMS_ALONE } else { FORMS };
    if reader.forms > most {
        reader
            .wrong
            .push(format!("{} forms (at most {most})", reader.forms));
    }
    match node.filter(|_| reader.wrong.is_empty()) {
        Some(node) => Ok(node),
        None => Err(reader.wrong),
    }
}

/// When a tree is put: how far the cycle is, and how far its station is in what it does.
#[derive(Debug, Clone, Copy)]
pub struct When {
    /// From 0 to 1, and again.
    pub cycle: f64,
    pub turn: f64,
    /// The light of its station.
    pub lit: f64,
    pub accent: &'static str,
}

impl Node {
    /// The names of what it holds: what one can look at alone.
    pub fn parts(&self) -> Vec<String> {
        match &self.is {
            Is::Group(all, _) => all.iter().map(|it| it.name.clone()).collect(),
            _ => Vec::new(),
        }
    }

    /// Where it is now, how it is turned, and how much of its light it gives.
    fn moved(&self, when: &When) -> (V3, M3, f64) {
        let (mut at, mut turn, mut light) = (self.at, self.turn, 1.0);
        for it in &self.motions {
            let t = match it.in_turn {
                true => when.turn,
                false => (when.cycle * it.period + it.phase).rem_euclid(1.0),
            };
            let wave = (t * TAU).sin();
            let round = match it.in_turn {
                true => it.amount.unwrap_or(360.0).to_radians() * ease(t),
                false => t * TAU,
            };
            match it.goes {
                Goes::Spin => {
                    let by = [round_x, round_y, round_z][it.axis](round);
                    turn = then(&turn, &by);
                }
                Goes::Bob => {
                    let how = if it.in_turn {
                        (t * TAU / 2.0).sin()
                    } else {
                        wave
                    };
                    at[2] += it.amount.unwrap_or(0.12) * how;
                }
                Goes::Slide => {
                    let how = if it.in_turn {
                        ease(t)
                    } else {
                        0.5 + 0.5 * wave
                    };
                    at[it.axis] += it.amount.unwrap_or(0.4) * how;
                }
                Goes::Pulse => {
                    light = if it.in_turn {
                        0.3 + 0.7 * t
                    } else {
                        0.55 + 0.45 * wave
                    };
                }
                Goes::Orbit => {
                    let (far, from) = (at[0].hypot(at[1]), at[1].atan2(at[0]));
                    let (s, c) = (from + round).sin_cos();
                    (at[0], at[1]) = (far * c, far * s);
                }
                Goes::Path => {
                    let t = if it.in_turn { ease(t) } else { t };
                    let along = t * (it.points.len() - 1) as f64;
                    let n = (along as usize).min(it.points.len() - 2);
                    let t = along - n as f64;
                    at = crate::space::between(it.points[n], it.points[n + 1], t);
                    at[2] += 0.25 * (t * TAU / 2.0).sin();
                }
            }
        }
        (at, turn, light)
    }

    fn look(&self, when: &When, light: f64) -> Look {
        let look = match self.colour {
            Colour::Named(look) => look,
            Colour::Accent => plain(when.accent),
        };
        match self.glows {
            true => look.glows(when.lit.max(0.35) * light + (1.0 - light) * 0.1),
            false => look,
        }
    }

    /// `named`: each thing that it holds is a part of its own.
    pub fn put(&self, paint: &mut Paint, frame: &Frame, when: &When, named: bool) {
        self.goes_in(paint, frame, when, &HashMap::new(), named);
    }

    fn goes_in(
        &self,
        paint: &mut Paint,
        frame: &Frame,
        when: &When,
        sockets: &HashMap<String, V3>,
        named: bool,
    ) {
        let (mut at, turn, light) = self.moved(when);
        if let Is::Use(_, Some(name), _) = &self.is {
            at = add(at, sockets.get(name).copied().unwrap_or_default());
        }
        let own = frame.within(at, &turn);
        match &self.is {
            Is::Form(solid, up) => {
                let look = self.look(when, light);
                paint.put(solid.clone(), own.within(*up, &STRAIGHT), look);
            }
            Is::Tube(to, r) => paint.tube(&own, [0.0; 3], *to, *r, self.look(when, light)),
            Is::Group(all, more) => {
                let mut sockets = sockets.clone();
                sockets.extend(more.iter().map(|(name, at)| (name.clone(), *at)));
                for (n, it) in all.iter().enumerate() {
                    if named {
                        paint.part = Some(n);
                    }
                    it.goes_in(paint, &own, when, &sockets, false);
                }
                if named {
                    paint.part = None;
                }
            }
            Is::Use(name, _, scale) => {
                if let Some(it) = objects::of(name) {
                    it.goes_in(paint, &own.sized(*scale), when, &HashMap::new(), false);
                }
            }
            Is::Repeat(shape, places) => {
                for at in places {
                    shape.goes_in(paint, &own.within(*at, &STRAIGHT), when, sockets, false);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const STILL: When = When {
        cycle: 0.0,
        turn: 0.0,
        lit: 1.0,
        accent: "#38bdf8",
    };

    #[test]
    fn all_that_is_wrong_is_said_at_once() {
        let wrong = json!({"kind": "group", "children": [
            {"kind": "slab", "size": [1, 1]},
            {"kind": "sphere", "r": 99},
            {"kind": "warp"},
            {"kind": "puck", "r": 1, "h": 1, "tone": "pink", "size": 3},
            {"kind": "use", "ref": "castle", "attach": "top"},
            {"kind": "sphere", "r": 1, "motion": {"kind": "fly"}},
        ]});
        let all = read(&wrong, false).unwrap_err();
        for said in [
            "size must be",
            "r = 99",
            "« warp »",
            "« pink »",
            "« size »",
            "« castle »",
            "socket « top »",
            "« fly »",
        ] {
            assert!(all.iter().any(|it| it.contains(said)), "{said} in {all:?}");
        }
        assert_eq!(all.len(), 8);
    }

    #[test]
    fn it_is_not_deeper_nor_bigger_than_what_can_be_drawn() {
        let mut deep = json!({"kind": "sphere", "r": 1});
        for _ in 0..12 {
            deep = json!({"kind": "group", "children": [deep]});
        }
        assert!(read(&deep, false).unwrap_err()[0].contains("too deep"));
        let many: Vec<_> = (0..161)
            .map(|_| json!({"kind": "sphere", "r": 1}))
            .collect();
        let many = json!({"kind": "group", "children": many});
        assert!(read(&many, false).unwrap_err()[0].contains("161 forms"));
        assert!(read(&many, true).is_ok());
    }

    #[test]
    fn a_thing_goes_where_it_is_hung_and_moves_as_it_says() {
        let tree = json!({"kind": "group", "sockets": {"top": [0, 0, 2]}, "children": [
            {"kind": "use", "ref": "chip", "attach": "top"},
            {"kind": "sphere", "r": 0.1, "at": [1, 0, 0], "motion": {"kind": "orbit"}},
        ]});
        let tree = read(&tree, false).unwrap();
        let put = |cycle: f64| {
            let mut paint = Paint::new();
            tree.put(&mut paint, &Frame::HERE, &When { cycle, ..STILL }, true);
            paint.pieces
        };
        let (now, later) = (put(0.0), put(0.25));
        assert!(now[0].frame.at[2] > 2.0 && now[0].part == Some(0));
        let last = |all: &[crate::paint::Piece]| all.last().unwrap().frame.at;
        assert!((last(&now)[0] - 1.0).abs() < 1e-9);
        assert!((last(&later)[1] - 1.0).abs() < 1e-9);
        // At the end of the cycle, all is where it was.
        assert_eq!(now.len(), later.len());
        let end = put(1.0);
        assert!(now
            .iter()
            .zip(&end)
            .all(|(a, b)| crate::space::long(crate::space::sub(a.frame.at, b.frame.at)) < 1e-9));
    }
}
