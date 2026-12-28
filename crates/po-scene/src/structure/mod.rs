//! What something is really made of: its things, what holds what, what goes to what, and how much there is of each. Nothing
//! stands for something else: a size, a height and a warmth are measures, and the scene says of what.

mod lay;
mod map;
mod read;
#[cfg(test)]
mod tests;

use self::lay::{Asked, Room};
pub use self::map::{of_map, Words};
pub(crate) use self::read::read;
use crate::eye::{Eye, Picture};
use crate::paint::{plain, Look as Matter, Paint, Piece, GHOST, TONES};
use crate::space::{add, between, ease, long, span, sub, times, Frame, Solid, V3};
use crate::stage::{Flat, Look};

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum As {
    /// What holds others is the ground under them; a size is a surface, a height is a height.
    #[default]
    City,
    /// What comes from others is after them.
    Layers,
    /// What is linked is near.
    Web,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Thing {
    pub label: String,
    /// What is said of it when it is chosen.
    pub text: String,
    /// The place of the one that holds it.
    pub inside: Option<usize>,
    pub size: Option<f64>,
    pub height: Option<f64>,
    pub heat: Option<f64>,
    pub tone: Option<&'static str>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Link {
    pub from: usize,
    pub to: usize,
    pub weight: f64,
    /// Something is seen going there.
    pub is_flow: bool,
}

/// What a structure is made from. The places are those of `things`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Given {
    pub title: String,
    pub caption: String,
    /// When it is not said, what is given decides.
    pub how: Option<As>,
    /// Of what are the sizes, the heights, the heats and the weights: nothing for one that is not used.
    pub measures: [String; 4],
    pub things: Vec<Thing>,
    pub links: Vec<Link>,
    pub chosen: Option<usize>,
}

/// The code of a project, that the server knows: whoever wrote the block only names it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Code {
    pub title: String,
    pub caption: String,
    pub project: String,
    /// From the directory of the project; empty for all of it.
    pub folder: String,
    pub how: Option<As>,
    /// The path of what is looked at first; empty for nothing.
    pub chosen: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Structure {
    pub title: String,
    pub caption: String,
    pub how: As,
    things: Vec<Thing>,
    links: Vec<Link>,
    /// Of what each measure is.
    measures: [String; 4],
    /// What is looked at first.
    pub chosen: Option<usize>,
    /// Which ones hold others.
    grounds: Vec<bool>,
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
    /// What goes to it, or to what it holds, and how much, the most first.
    pub from: Vec<(usize, f64)>,
    pub to: Vec<(usize, f64)>,
}

impl Given {
    /// Laid out. The places that it speaks of are those of its things: whoever gives it made sure of that.
    pub fn made(self) -> Result<Structure, Vec<String>> {
        let Self {
            title,
            caption,
            how,
            measures,
            things,
            links,
            chosen,
        } = self;
        let many = things.len();
        let links: Vec<Link> = links
            .into_iter()
            .filter(|it| it.from < many && it.to < many && it.from != it.to)
            .collect();
        let pairs: Vec<(usize, usize)> = links.iter().map(|it| (it.from, it.to)).collect();
        let ranks = lay::ranks(many, &pairs);
        let inside: Vec<Option<usize>> = things.iter().map(|it| it.inside).collect();
        let has_size = things.iter().any(|it| it.size.is_some());
        let how = how.unwrap_or_else(|| {
            let holds = inside.iter().any(Option::is_some);
            // Only a city shows a height, and how much there is of what is held.
            if things.iter().any(|it| it.height.is_some())
                || (holds && has_size)
                || pairs.is_empty()
            {
                return As::City;
            }
            if ranks.is_some() {
                As::Layers
            } else {
                As::Web
            }
        });
        if how == As::Layers && ranks.is_none() {
            return Err(vec![
                "as layers: some of the links go round, so that nothing comes first (web shows them)".into(),
            ]);
        }
        let mut grounds = vec![false; many];
        inside.iter().flatten().for_each(|n| grounds[*n] = true);
        // What holds others is a ground: it has no height.
        let ends = things.iter().zip(&grounds).filter(|it| !it.1);
        let highest = ends.filter_map(|it| it.0.height).fold(1e-12, f64::max);
        // When no size is said, all of them are as big.
        let size: Vec<f64> = things
            .iter()
            .map(|it| {
                if has_size {
                    it.size.unwrap_or(0.0)
                } else {
                    1.0
                }
            })
            .collect();
        let high: Vec<Option<f64>> = things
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
        let colors = colors(&things);
        let chosen = chosen.filter(|it| *it < many);
        Ok(Structure {
            title,
            caption,
            how,
            things,
            links,
            measures,
            chosen,
            grounds,
            rooms,
            colors,
        })
    }
}

/// By how much, when that is what it says; or by which of the first ones holds each.
fn colors(things: &[Thing]) -> Vec<&'static str> {
    let hottest = things.iter().filter_map(|it| it.heat).fold(0.0, f64::max);
    let is_warm = things.iter().any(|it| it.heat.is_some());
    let groups = groups(things);
    let one = |(n, it): (usize, &Thing)| match (it.heat, it.tone) {
        (Some(heat), _) => {
            let at = heat / hottest.max(1e-12) * (HEATS.len() - 1) as f64;
            HEATS[at.round() as usize]
        }
        (None, Some(tone)) => tone,
        (None, None) if is_warm => HEATS[0],
        (None, None) => TONES.get(groups[n]).map_or(OTHER, |it| it.1),
    };
    things.iter().enumerate().map(one).collect()
}

/// Which group each thing is of, the biggest being the first: what holds it, or, when almost all of it is in one of those, what
/// that one holds. What nothing holds is a group too.
fn groups(things: &[Thing]) -> Vec<usize> {
    const ALMOST_ALL: f64 = 0.55;
    let many = things.len();
    let mut grounds = vec![false; many];
    things
        .iter()
        .filter_map(|it| it.inside)
        .for_each(|n| grounds[n] = true);
    let ends: Vec<usize> = (0..many).filter(|n| !grounds[*n]).collect();
    let has_size = things.iter().any(|it| it.size.is_some());
    let weight = |n: usize| {
        if has_size {
            things[n].size.unwrap_or(0.0)
        } else {
            1.0
        }
    };
    let all: f64 = ends.iter().map(|n| weight(*n)).sum();
    let mut opened: Vec<usize> = Vec::new();
    loop {
        // The widest one that holds it, of those that are not opened.
        let of = |mut n: usize| {
            let mut group = grounds[n].then_some(n).filter(|n| !opened.contains(n));
            while let Some(next) = things[n].inside {
                if opened.contains(&next) {
                    return group.or(Some(next));
                }
                (n, group) = (next, Some(next));
            }
            group
        };
        let mut sums: Vec<(Option<usize>, f64)> = Vec::new();
        for n in &ends {
            let group = of(*n);
            match sums.iter_mut().find(|it| it.0 == group) {
                Some(sum) => sum.1 += weight(*n),
                None => sums.push((group, weight(*n))),
            }
        }
        sums.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if let Some((Some(first), sum)) = sums.first() {
            let holds = |n: usize| things[n].inside == Some(*first) && grounds[n];
            if *sum > ALMOST_ALL * all && !opened.contains(first) && (0..many).any(holds) {
                opened.push(*first);
                continue;
            }
        }
        let rank = |n| {
            sums.iter()
                .position(|it| it.0 == of(n))
                .unwrap_or(sums.len())
        };
        return (0..many).map(rank).collect();
    }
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
        self.grounds[n]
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

    /// Whether it is this one, or this one holds it.
    fn is_part(&self, n: usize, of: usize) -> bool {
        n == of || self.is_within(n, of)
    }

    /// The links that are seen: all of them, or those of the one that is chosen and of what it holds. When there are too
    /// many of these, only what they go to is said, as a whole: a folder, and not each of its files.
    fn shown(&self, chosen: Option<usize>) -> Vec<Link> {
        const MANY: usize = 24;
        let Some(chosen) = chosen else {
            // In a city, all the links at once hide it: they are seen when they are few, or when one asks for them.
            let is_quiet = self.how == As::City && self.links.len() > 40;
            return self
                .links
                .iter()
                .filter(|it| it.is_flow || !is_quiet)
                .copied()
                .collect();
        };
        let ends = |it: &Link| [it.from, it.to].map(|n| self.is_part(n, chosen));
        let its: Vec<Link> = self
            .links
            .iter()
            .filter(|it| ends(it).contains(&true))
            .copied()
            .collect();
        if its.len() <= MANY {
            return its;
        }
        // The widest one that holds it, and not what is chosen.
        let whole = |mut n: usize| {
            while let Some(next) = self.things[n].inside {
                if self.is_part(chosen, next) {
                    break;
                }
                n = next;
            }
            n
        };
        let mut all: Vec<Link> = Vec::new();
        for it in its {
            let (from, to) = match ends(&it) {
                [true, false] => (chosen, whole(it.to)),
                [false, true] => (whole(it.from), chosen),
                _ => continue,
            };
            match all.iter_mut().find(|it| (it.from, it.to) == (from, to)) {
                Some(link) => {
                    link.weight += it.weight;
                    link.is_flow |= it.is_flow;
                }
                None => all.push(Link { from, to, ..it }),
            }
        }
        all
    }

    /// Which ones are seen when one is chosen: that one, what it holds, what holds it, and what they are linked to.
    fn lit(&self, chosen: Option<usize>) -> Vec<bool> {
        let Some(chosen) = chosen else {
            return vec![true; self.things.len()];
        };
        let its: Vec<bool> = (0..self.things.len())
            .map(|n| self.is_part(n, chosen))
            .collect();
        let mut lit = its.clone();
        for it in &self.links {
            lit[it.from] |= its[it.to];
            lit[it.to] |= its[it.from];
        }
        for it in self.shown(Some(chosen)) {
            (lit[it.from], lit[it.to]) = (true, true);
        }
        let mut at = self.things[chosen].inside;
        while let Some(next) = at {
            lit[next] = true;
            at = self.things[next].inside;
        }
        lit
    }

    /// Where a link leaves a thing of a city: from its roof, or from that of what stands in its middle.
    fn roof(&self, n: usize) -> V3 {
        let [right, away, up] = self.rooms[n].top();
        if !self.holds(n) {
            return [right, away, up];
        }
        let is_under = |it: &Room| {
            let is_in = |k: usize, at: f64| (it.at[k]..=it.at[k] + it.size[k]).contains(&at);
            is_in(0, right) && is_in(1, away)
        };
        let roofs = self
            .rooms
            .iter()
            .filter(|it| is_under(it))
            .map(|it| it.top()[2]);
        [right, away, roofs.fold(up, f64::max)]
    }

    /// How far it is built: what holds others first, and from the left to the right.
    fn built(&self, n: usize, seconds: f64) -> f64 {
        let [right, ..] = self.rooms[n].middle();
        let begins = 0.35 * self.deep(n) as f64 + 0.5 * span(right, -8.0, 8.0);
        ease(span(seconds, begins, begins + 0.7))
    }

    /// The way of a link, as short pieces: over what it passes, or bent from one sheet to the next.
    fn way(&self, it: &Link, many: usize) -> Vec<V3> {
        let (a, b) = (&self.rooms[it.from], &self.rooms[it.to]);
        let parts = if many > 80 { 6 } else { 14 };
        let (from, to, lean): (V3, V3, V3) = match self.how {
            As::City => {
                let (from, to) = (self.roof(it.from), self.roof(it.to));
                let far = long(sub(from, to));
                // Over what stands between them, and not out of the picture.
                let over =
                    (0.8 + 0.45 * far).min((lay::TALLEST + 1.2 - from[2].max(to[2])).max(0.6));
                (from, to, [0.0, 0.0, over])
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
        let lit = self.lit(chosen);
        for (n, room) in self.rooms.iter().enumerate() {
            let built = self.built(n, seconds);
            if built < 0.02 {
                continue;
            }
            let is_seen = lit[n];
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
        let links = self.shown(chosen);
        let most = links.iter().map(|it| it.weight).fold(1e-12, f64::max);
        for (n, it) in links.iter().enumerate() {
            let built = self
                .built(it.from, seconds - 0.7)
                .min(self.built(it.to, seconds - 0.7));
            if built < 0.02 {
                continue;
            }
            let way: Vec<V3> = self.way(it, links.len()).into_iter().map(there).collect();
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
        let is_of = |it: &Link, n| self.is_part(it.from, n) || self.is_part(it.to, n);
        let goes = |it: &Link| it.is_flow || look.only.is_some_and(|n| is_of(it, n));
        !look.is_still && (look.seconds < BUILT || self.links.iter().any(goes))
    }

    /// The names that there is room for in a picture of `wide` points: those that hold others first, then the biggest.
    pub fn notes(&self, look: &Look, wide: f64) -> Vec<Note> {
        const LETTER: f64 = 6.4;
        const LINE: f64 = 17.0;
        let eye = self.eye(look);
        let high = wide / look.aspect.max(0.1);
        let chosen = look.only.filter(|it| *it < self.things.len());
        let lit = self.lit(chosen);
        let mut all: Vec<usize> = (0..self.things.len()).filter(|n| lit[*n]).collect();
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
        let seconds = if look.is_still { 1e6 } else { look.seconds };
        // Where each name goes is chosen once all is built: none gives its place to another on the way.
        let mut taken: Vec<[f64; 4]> = Vec::new();
        let mut notes = Vec::new();
        let mut many = 0;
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
                (!taken.iter().any(meets)).then_some((*place, *over, own))
            };
            let Some((place, over, own)) = places.iter().find_map(free) else {
                continue;
            };
            taken.push(own);
            many += 1;
            // It comes with what it names, and goes up with it.
            let built = self.built(n, seconds);
            if built > 0.1 {
                let from = match self.how {
                    As::City => [place[0], place[1], room.at[2]],
                    _ => room.middle(),
                };
                let place = between(from, place, built);
                let [x, y] = eye.place(there(place), look.aspect);
                let at = [
                    within(x * wide, half, wide) / wide,
                    within(y * high + over, LINE / 2.0, high) / high,
                ];
                notes.push(Note {
                    at,
                    text,
                    is_ground: self.holds(n),
                });
            }
            if many == most {
                break;
            }
        }
        notes
    }

    /// The thing that is there in the picture, the nearest one to us.
    pub fn under(&self, look: &Look, at: Flat) -> Option<usize> {
        self.first(self.eye(look).ray(at, look.aspect))
    }

    /// What is behind the others, or too small for one to see it.
    pub fn unseen(&self, look: &Look) -> Vec<String> {
        const ACROSS: usize = 192;
        const DOWN: usize = 108;
        let eye = self.eye(look);
        let mut is_seen = vec![false; self.things.len()];
        for n in 0..ACROSS * DOWN {
            let part = |n: usize, all: usize| (n as f64 + 0.5) / all as f64;
            let at = [part(n % ACROSS, ACROSS), part(n / ACROSS, DOWN)];
            if let Some(n) = self.first(eye.ray(at, look.aspect)) {
                is_seen[n] = true;
            }
        }
        let all = (0..self.things.len()).filter(|n| !is_seen[*n] && !self.holds(*n));
        all.map(|n| self.things[n].label.clone()).collect()
    }

    /// The first thing on a way.
    fn first(&self, (from, way): (V3, V3)) -> Option<usize> {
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
        let measures = [it.size, it.height, it.heat]
            .into_iter()
            .zip(&self.measures);
        let (mut from, mut to) = (Vec::<(usize, f64)>::new(), Vec::<(usize, f64)>::new());
        for link in self.shown(Some(n)) {
            let (all, other) = match [link.from, link.to].map(|it| self.is_part(it, n)) {
                [true, false] => (&mut to, link.to),
                [false, true] => (&mut from, link.from),
                _ => continue,
            };
            match all.iter_mut().find(|it| it.0 == other) {
                Some(known) => known.1 += link.weight,
                None => all.push((other, link.weight)),
            }
        }
        for all in [&mut from, &mut to] {
            all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        }
        Some(About {
            label: it.label.clone(),
            text: it.text.clone(),
            inside,
            measures: measures
                .filter_map(|(it, of)| Some((of.clone(), it?)))
                .collect(),
            from,
            to,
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

    /// Of what are its surface or its volume, its height, its warmth, and how strong its links are; nothing for one that is
    /// not said.
    pub fn measures(&self) -> [&str; 4] {
        [0, 1, 2, 3].map(|n| &*self.measures[n])
    }

    /// Whether it holds others.
    pub fn is_ground(&self, n: usize) -> bool {
        self.grounds.get(n).is_some_and(|it| *it)
    }
}

/// From little to much.
pub fn heats() -> [&'static str; 7] {
    HEATS
}
