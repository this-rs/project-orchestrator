//! Where the stations are, whose turn it is, and all that is there at a moment.

use std::f64::consts::{PI, TAU};

use crate::eye::{Eye, Picture};
use crate::machines::{self, Moment};
use crate::opens::{fits, opened, Opens};
use crate::paint::{matter, plain, Ground, Look as Matter, Paint, Piece};
use crate::space::{
    add, between, ease, long, round_z, span, sub, times, Frame, Solid, STRAIGHT, V3,
};
use crate::tree::When;
use crate::{objects, Build, Layout, Scene, Stands, Station};

/// The base of a station.
pub(crate) const WIDE: f64 = 1.78;
const HIGH: f64 = 0.42;
/// How high it is with what stands on it, more or less.
pub(crate) const TALL: f64 = 3.2;
/// From the middle of one to the middle of the next one.
const APART: f64 = 4.6;

/// How one looks at it, and when.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    /// Since it is on the screen.
    pub seconds: f64,
    /// It is built, and nothing moves.
    pub is_still: bool,
    /// How far one went round it, and over it, in radians.
    pub around: f64,
    pub over: f64,
    pub closer: f64,
    /// How far one went to the right and up, 1 being what one sees on that side of the middle.
    pub aside: Flat,
    /// Whether what is near is bigger, when it is not as the scene says it.
    pub is_deep: Option<bool>,
    /// Its width over its height.
    pub aspect: f64,
    /// From 0 to 1, how far its parts are from each other.
    pub apart: f64,
    /// The only part that is looked at.
    pub only: Option<usize>,
    /// Without its half that is in front.
    pub cut: bool,
}

impl Default for Look {
    fn default() -> Self {
        Self {
            seconds: 0.0,
            is_still: false,
            around: 0.0,
            over: 0.0,
            closer: 1.0,
            aside: [0.0; 2],
            is_deep: None,
            aspect: 2.0,
            apart: 0.0,
            only: None,
            cut: false,
        }
    }
}

/// To the right of who looks, and away from them.
pub type Flat = [f64; 2];

/// A place on an ellipse, by its angle on the screen: 0 on the right, 90 at the bottom.
fn round(a: f64, [wide, deep]: Flat) -> Flat {
    let (s, c) = a.to_radians().sin_cos();
    [wide * c, -deep * s]
}

/// So many places from an angle to another one, as far from each other along the way: by equal angles, those of the sides
/// would be close to each other. `to_the_ends`: the first and the last are there.
fn along(many: usize, (from, all): (f64, f64), radii: Flat, to_the_ends: bool) -> Vec<Flat> {
    const FINE: usize = 720;
    let at = |k: usize| round(from + all * k as f64 / FINE as f64, radii);
    let mut far = vec![0.0];
    for k in 1..=FINE {
        let (a, b) = (at(k - 1), at(k));
        far.push(far[k - 1] + (a[0] - b[0]).hypot(a[1] - b[1]));
    }
    let share = |n: usize| match to_the_ends {
        true => n as f64 / (many - 1).max(1) as f64,
        false => (n as f64 + 0.5) / many as f64,
    };
    let place = |n: usize| {
        at(far
            .partition_point(|it| *it < share(n) * far[FINE])
            .min(FINE))
    };
    (0..many).map(place).collect()
}

/// The middle of each station.
pub(crate) fn places(shape: Layout, many: usize, angles: &[f64]) -> Vec<Flat> {
    let far = (APART * 1.06 * many as f64 / TAU).max(4.4);
    let all = 0..many;
    match shape {
        Layout::Solo => vec![[0.0, 0.0]; many],
        Layout::Compact => {
            let row = match many {
                0..=4 => many.max(1),
                5 | 6 => 3,
                _ => 4,
            };
            let rows = many.div_ceil(row);
            all.map(|n| {
                let (line, at) = (n / row, n % row);
                // One row goes to the right, the next one comes back.
                let at = if line % 2 == 0 { at } else { row - 1 - at };
                let right = (at as f64 - (row - 1) as f64 / 2.0) * APART;
                [right, ((rows - 1) as f64 / 2.0 - line as f64) * APART]
            })
            .collect()
        }
        // The bottom is left free: it begins on its left, and ends on its right.
        Layout::Ring if angles.len() == many => angles
            .iter()
            .map(|a| round(*a, [far * 1.12, far]))
            .collect(),
        Layout::Ring => along(many, (110.0, 320.0), [far * 1.12, far], false),
        Layout::Stadium => along(many, (110.0, 320.0), [far * 1.4, far * 0.9], false),
        Layout::Arch => {
            let far = (APART * 1.1 * (many - 1) as f64 / PI).max(5.2);
            along(many, (180.0, 180.0), [far * 1.1, far * 0.9], true)
        }
        Layout::Wings => {
            let left = many.div_ceil(2);
            all.map(|n| {
                let (side, n, of) = match n < left {
                    true => (-1.0, n, left),
                    false => (1.0, n - left, many - left),
                };
                let away = ((of - 1) as f64 / 2.0 - n as f64) * APART;
                let bend = (0.06 * away * away).min(1.7);
                [side * (APART * 0.95 - bend), away]
            })
            .collect()
        }
        Layout::Corners => {
            let row = (many as f64).sqrt().ceil() as usize;
            let rows = many.div_ceil(row);
            all.map(|n| {
                let right = ((n % row) as f64 - (row - 1) as f64 / 2.0) * APART * 1.25;
                [
                    right,
                    ((rows - 1) as f64 / 2.0 - (n / row) as f64) * APART * 1.25,
                ]
            })
            .collect()
        }
    }
}

/// What goes from one to another: what waits for what, or the order in which they are said.
fn links(scene: &Scene) -> Vec<(usize, usize)> {
    let many = scene.stations.len();
    let waits = scene.stations.iter().enumerate();
    let waits: Vec<(usize, usize)> = waits
        .flat_map(|(n, it)| it.after.iter().map(move |from| (*from, n)))
        .collect();
    if !waits.is_empty() || many < 2 || scene.shape == Layout::Corners {
        return waits;
    }
    let mut all: Vec<(usize, usize)> = (1..many).map(|n| (n - 1, n)).collect();
    if matches!(scene.shape, Layout::Ring | Layout::Stadium) {
        all.push((many - 1, 0));
    }
    all
}

/// How many are before each, one after the other.
fn ranks(stations: &[Station]) -> Vec<usize> {
    let mut ranks = vec![0; stations.len()];
    for _ in 0..stations.len() {
        for (n, it) in stations.iter().enumerate() {
            let after = it.after.iter().map(|from| ranks[*from] + 1).max();
            ranks[n] = after.unwrap_or(0).min(stations.len());
        }
    }
    ranks
}

/// When each one begins to be built, and how long it takes.
fn works(scene: &Scene) -> (Vec<f64>, f64) {
    const ONE: f64 = 1.7;
    let many = scene.stations.len();
    let begins: Vec<f64> = match scene.build {
        Build::Parallel => vec![0.0; many],
        Build::Sequential => (0..many).map(|n| n as f64 * ONE * 0.62).collect(),
        Build::Waves => ranks(&scene.stations)
            .into_iter()
            .map(|n| n as f64 * ONE * 0.72)
            .collect(),
    };
    let last = begins.iter().copied().fold(0.0, f64::max);
    // What it says, and never so long that one waits for it.
    let all = scene.lasts.unwrap_or((last + ONE).min(8.0));
    let by = all / (last + ONE);
    (begins.into_iter().map(|it| it * by).collect(), ONE * by)
}

/// The middle of a station, in the world that this crate has.
pub(crate) fn middle([right, away]: Flat) -> V3 {
    [-right, away, 0.0]
}

/// How a station is at a moment.
#[derive(Debug, Clone, Copy)]
pub(crate) struct State {
    pub at: Flat,
    /// From 0 to 1.
    pub built: f64,
    /// One sees what is still to be built.
    pub is_planned: bool,
    pub is_worked_on: bool,
    pub has_failed: bool,
    pub is_served: bool,
    /// How far it is in what it does when it is its turn, and how much light it has.
    pub turn: f64,
    pub lit: f64,
    /// How far the whole is in its cycle, and how many turns were taken since the beginning.
    pub cycle: f64,
    pub step: usize,
}

/// A light that goes somewhere.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Spark {
    pub at: V3,
    pub r: f64,
    pub tone: &'static str,
}

/// All that is to be drawn at a moment.
pub(crate) struct Now<'a> {
    pub stations: &'a [Station],
    pub states: Vec<State>,
    pub links: &'a [(usize, usize)],
    pub sparks: Vec<Spark>,
    pub seconds: f64,
    pub is_bare: bool,
    pub opens: Opens,
}

/// What is red says that it went wrong: the rest keeps how dark it is.
fn failed(look: Matter) -> Matter {
    let dark = ["#1b1e2b", "#2b3144", "#48506b"].contains(&look.color);
    match look.is_ghost || dark {
        true => look,
        false => plain("#c2525c"),
    }
}

impl Now<'_> {
    pub fn pieces(&self) -> Vec<Piece> {
        let mut p = Paint::new();
        if !self.is_bare {
            let places: Vec<Flat> = self.states.iter().map(|it| it.at).collect();
            board(&mut p, &places);
            for (from, to) in self.links {
                rail(&mut p, middle(places[*from]), middle(places[*to]));
            }
        }
        for (n, (it, now)) in self.stations.iter().zip(&self.states).enumerate() {
            self.station(&mut p, n, it, now);
        }
        for it in &self.sparks {
            p.ball(&Frame::HERE, it.at, it.r, plain(it.tone).glows(1.0));
        }
        p.pieces
    }

    fn station(&self, p: &mut Paint, n: usize, it: &Station, now: &State) {
        let foot = Frame {
            at: middle(now.at),
            ..Frame::HERE
        };
        // Its base is there as soon as somebody thought of it.
        let built = if now.is_planned { 1.0 } else { now.built };
        p.ground = Ground {
            frame: foot,
            built,
            is_planned: false,
        };
        let mut own = foot;
        let tone = if now.has_failed { "#f87171" } else { it.tone };
        if !self.is_bare {
            p.puck(&foot, [0.0; 3], WIDE, HIGH, matter("satin"));
            let edge = vec![
                [1.63, 0.0],
                [1.74, 0.0],
                [1.74, 0.05],
                [1.63, 0.05],
                [1.63, 0.0],
            ];
            let on = match (now.is_served, now.built < 0.02) {
                (true, _) => 0.4 + 0.6 * now.lit,
                (false, true) => 0.0,
                (false, false) => 0.3,
            };
            let around = foot.within([0.0, 0.0, HIGH], &STRAIGHT);
            p.put(Solid::Turned(edge, 48), around, plain(tone).glows(on));
            own = foot.within([0.0, 0.0, HIGH], &STRAIGHT);
        }
        p.ground = Ground {
            frame: foot,
            built: now.built,
            is_planned: now.is_planned,
        };
        let first = p.pieces.len();
        let is_alone = self.stations.len() == 1;
        match &it.stands {
            Stands::Machine(name) => {
                let moment = Moment {
                    cycle: now.cycle,
                    is_served: now.is_served,
                    turn: now.turn,
                    lit: now.lit,
                    rank: n,
                    step: now.step,
                    tone,
                };
                machines::put(name, p, &own, &moment);
            }
            Stands::Object(tree) => {
                let when = When {
                    cycle: now.cycle,
                    turn: now.turn,
                    lit: now.lit,
                    accent: tone,
                };
                tree.put(p, &own.sized(fits(tree, self.is_bare)), &when, is_alone);
                if is_alone && self.opens != Opens::default() {
                    let own = p.pieces.split_off(first);
                    p.pieces.extend(opened(own, &self.opens));
                }
            }
        }
        if now.has_failed {
            p.pieces[first..]
                .iter_mut()
                .for_each(|it| it.look = failed(it.look));
        }
        p.ground = Ground {
            frame: Frame::HERE,
            built: 1.0,
            is_planned: false,
        };
        if now.is_worked_on {
            builders(p, &foot, tone, now.built, self.seconds + n as f64);
        }
    }
}

/// What all of them stand on.
fn board(p: &mut Paint, places: &[Flat]) {
    const ROUND: f64 = 1.5;
    let far = |n: usize| places.iter().map(|it| it[n].abs()).fold(0.0, f64::max) + 2.5;
    let (x, y) = (far(0), far(1));
    let mut outline = Vec::new();
    for (n, (a, b)) in [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)]
        .into_iter()
        .enumerate()
    {
        for k in 0..=6 {
            let (s, c) = ((n as f64 + f64::from(k) / 6.0) * PI / 2.0).sin_cos();
            outline.push([a * (x - ROUND) + ROUND * c, b * (y - ROUND) + ROUND * s]);
        }
    }
    let under = Frame {
        at: [0.0, 0.0, -0.22],
        ..Frame::HERE
    };
    p.put(
        Solid::Pushed(outline, Vec::new(), 0.22),
        under,
        plain("#1c2130"),
    );
}

fn rail(p: &mut Paint, a: V3, b: V3) {
    let way = sub(b, a);
    let free = long(way) - 2.0 * WIDE;
    if free < 0.1 {
        return;
    }
    let turn = round_z(way[1].atan2(way[0]));
    let own = Frame {
        at: times(add(a, b), 0.5),
        turn,
        size: 1.0,
    };
    p.slab(
        &own,
        [-free / 2.0 - 0.1, -0.3, 0.0],
        [free + 0.2, 0.6, 0.07],
        matter("satin"),
    );
    p.slab(
        &own,
        [-free / 2.0 - 0.1, -0.06, 0.07],
        [free + 0.2, 0.12, 0.03],
        plain("#4a5370"),
    );
    // It says which way it goes.
    let point = vec![[0.22, 0.0], [-0.16, 0.24], [-0.16, -0.24]];
    p.put(
        Solid::Pushed(point, Vec::new(), 0.05),
        own.within([0.0, 0.0, 0.09], &STRAIGHT),
        plain("#7f88a8"),
    );
}

/// Two agents go round what they build, and up with it.
fn builders(p: &mut Paint, foot: &Frame, tone: &'static str, built: f64, seconds: f64) {
    let Some(agent) = objects::of("agent") else {
        return;
    };
    for k in 0..2 {
        let (s, c) = (seconds * 1.5 + f64::from(k) * PI).sin_cos();
        let high = HIGH + 0.5 + built * TALL * 0.75 + 0.12 * (seconds * 5.0 + f64::from(k)).sin();
        let at = [2.0 * c, 2.0 * s, high];
        let when = When {
            cycle: (seconds / 4.0).fract(),
            turn: 0.0,
            lit: 1.0,
            accent: tone,
        };
        agent.put(p, &foot.within(at, &STRAIGHT), &when, false);
        let works = [0.35 * c, 0.35 * s, HIGH + built * TALL * 0.7];
        p.tube(
            foot,
            [at[0], at[1], at[2] + 0.1],
            works,
            0.022,
            plain(tone).glows(0.9),
        );
    }
}

impl Scene {
    fn now<'a>(&'a self, links: &'a [(usize, usize)], look: &Look) -> Now<'a> {
        let many = self.stations.len();
        let (begins, takes) = works(self);
        let ends = begins.iter().copied().fold(0.0, f64::max) + takes;
        // When nothing moves, one sees the first one at the end of what it does.
        let seconds = if look.is_still {
            ends + self.step * 0.8
        } else {
            look.seconds
        };
        let after = ((seconds - ends) / self.step).max(0.0);
        let (step, far) = (after as usize, after.fract());
        let is_built = seconds >= ends;
        let served = (step + self.home) % many;
        let lit = ease(span(far, 0.0, 0.12)) * (1.0 - ease(span(far, 0.92, 1.0)));
        let places = places(self.shape, many, &self.angles);
        let state = |n: usize| {
            let built = if look.is_still {
                1.0
            } else {
                span(seconds, begins[n], begins[n] + takes)
            };
            // One alone is always the one that works.
            let is_served = is_built && (served == n || many == 1);
            State {
                at: places[n],
                built,
                is_planned: false,
                is_worked_on: built > 0.02 && built < 0.98,
                has_failed: false,
                is_served,
                turn: if is_served {
                    span(far, 0.08, 0.86)
                } else {
                    0.0
                },
                lit: match (is_served, many) {
                    (false, _) => 0.0,
                    (true, 1) => 1.0,
                    (true, _) => lit,
                },
                cycle: (after / many as f64).fract(),
                step,
            }
        };
        let goes = ease(span(far, 0.8, 1.0));
        let is_sent = is_built && !look.is_still && many > 1 && goes > 0.0;
        let sent = links.iter().filter(|it| is_sent && it.0 == served);
        let sparks = sent.map(|(from, to)| {
            let mut at = between(middle(places[*from]), middle(places[*to]), goes);
            at[2] = 0.26 + 0.9 * (goes * PI).sin();
            Spark {
                at,
                r: 0.17,
                tone: self.stations[*from].tone,
            }
        });
        let mut opens = self.opens.clone();
        opens.apart = opens.apart.max(look.apart);
        if let Some(only) = look.only {
            opens.only = vec![only];
        }
        if look.cut && opens.cut.is_none() {
            // What is in front goes away: one looks from there.
            opens.cut = Some((1, 0.0, -1.0));
        }
        Now {
            stations: &self.stations,
            sparks: sparks.collect(),
            states: (0..many).map(state).collect(),
            links,
            seconds,
            is_bare: self.is_bare,
            opens,
        }
    }

    fn eye(&self, look: &Look) -> Eye {
        if self.stations.len() > 1 {
            let places = places(self.shape, self.stations.len(), &self.angles);
            return Eye::over(&places, self.focal, look);
        }
        // One that is being built is seen from where it will be, and one that opens stays where it was.
        let whole = Look {
            is_still: true,
            apart: look.apart,
            ..Look::default()
        };
        Eye::on(&self.now(&[], &whole).pieces(), self.focal, look)
    }

    /// All of it at a moment.
    pub fn at(&self, look: &Look) -> Picture {
        let links = links(self);
        self.eye(look)
            .picture(&self.now(&links, look).pieces(), look)
    }

    /// Where the foot of each station is in the picture: from its left and from its top, 1 being all of it.
    pub fn feet(&self, look: &Look) -> Vec<Flat> {
        if self.stations.len() < 2 {
            return Vec::new();
        }
        let eye = self.eye(look);
        let places = places(self.shape, self.stations.len(), &self.angles);
        places
            .into_iter()
            .map(|it| eye.foot(it, look.aspect))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{read, MACHINES};

    fn of(source: &str) -> Scene {
        crate::tests::shown(source).unwrap().scenes.remove(0)
    }

    fn with(layout: &str, many: usize) -> Scene {
        let all: Vec<String> = (0..many)
            .map(|n| {
                format!(
                    r#"{{"mech":"{}","label":"{n}"}}"#,
                    MACHINES[n % MACHINES.len()]
                )
            })
            .collect();
        of(&format!(
            r#"{{"layout":"{layout}","stations":[{}]}}"#,
            all.join(",")
        ))
    }

    /// How long it is being built, and how long it takes for all of them to have their turn.
    fn lasts(scene: &Scene) -> (f64, f64) {
        let (begins, takes) = works(scene);
        let ends = begins.into_iter().fold(0.0, f64::max) + takes;
        (ends, scene.step * scene.stations.len() as f64)
    }

    fn pieces(scene: &Scene, look: &Look) -> Vec<Piece> {
        scene.now(&links(scene), look).pieces()
    }

    #[test]
    fn no_station_is_over_another_one() {
        for (name, shape, least, most) in crate::LAYOUTS {
            for many in least..=most {
                let all = places(shape, many, &[]);
                for (n, a) in all.iter().enumerate() {
                    for b in &all[n + 1..] {
                        let far = (a[0] - b[0]).hypot(a[1] - b[1]);
                        assert!(far > 2.0 * WIDE + 0.3, "{name} {many}: {far}");
                    }
                }
            }
        }
    }

    #[test]
    fn there_is_never_more_than_what_a_phone_draws() {
        for (name, _, _, most) in crate::LAYOUTS {
            let scene = with(name, most);
            for n in 0..40 {
                let look = Look {
                    seconds: f64::from(n) * 0.7,
                    ..Look::default()
                };
                let groups = scene.at(&look).groups;
                let seen: usize = groups
                    .iter()
                    .map(|it| it.rows.len() / crate::paint::ROW)
                    .sum();
                assert!(
                    groups.len() <= 48 && seen <= 1024,
                    "{name}: {} {seen}",
                    groups.len()
                );
                assert!(groups
                    .iter()
                    .all(|it| it.rows.iter().all(|it| it.is_finite())));
            }
        }
    }

    #[test]
    fn it_is_built_in_the_order_that_it_says() {
        let told = of(crate::tests::TOLD);
        let (begins, _) = works(&told);
        assert!(begins[0] < begins[1] && begins[1] < begins[2]);
        let many = |seconds: f64| {
            pieces(
                &told,
                &Look {
                    seconds,
                    ..Look::default()
                },
            )
            .len()
        };
        let (ends, _) = lasts(&told);
        assert!(many(0.1) < many(ends * 0.5) && many(ends * 0.5) < many(ends + 0.1) + 40);
        // Waves: two that wait for the same one are built together.
        let waves = of(
            r#"{"stations":[{"mech":"drawers"},{"mech":"drawers","after":[0]},{"mech":"drawers","after":[0]}]}"#,
        );
        let (begins, _) = works(&waves);
        assert!(begins[1] == begins[2] && begins[0] < begins[1]);
    }

    #[test]
    fn nothing_moves_when_one_asks_for_it() {
        let scene = with("ring", 5);
        let still = |seconds| {
            scene.at(&Look {
                seconds,
                is_still: true,
                ..Look::default()
            })
        };
        assert_eq!(still(0.0), still(12.3));
    }

    #[test]
    fn it_comes_back_to_where_it_was() {
        let scene = with("compact", 4);
        let (ends, cycle) = lasts(&scene);
        let at = |seconds| {
            pieces(
                &scene,
                &Look {
                    seconds,
                    ..Look::default()
                },
            )
        };
        // The hand of a machine chooses by the step: twelve steps are the same for three and for four.
        let (a, b) = (at(ends + 0.5), at(ends + 0.5 + cycle * 3.0));
        assert_eq!(a.len(), b.len());
        assert!(a
            .iter()
            .zip(&b)
            .all(|(a, b)| long(sub(a.frame.at, b.frame.at)) < 1e-6));
    }

    #[test]
    fn an_object_opens_and_one_of_its_parts_is_looked_at() {
        let scene = of(
            r#"{"kind":"group","children":[{"kind":"puck","r":1,"h":0.3},{"kind":"puck","r":1,"h":0.3,"at":[0,0,1]}]}"#,
        );
        let of = |apart, only| {
            pieces(
                &scene,
                &Look {
                    is_still: true,
                    apart,
                    only,
                    ..Look::default()
                },
            )
        };
        let own = |all: &[Piece]| {
            all.iter()
                .filter(|it| it.part.is_some())
                .map(|it| it.frame.at[2])
                .collect::<Vec<_>>()
        };
        let (shut, open) = (own(&of(0.0, None)), own(&of(1.0, None)));
        assert!(open[1] - open[0] > (shut[1] - shut[0]) * 1.8);
        let dark = of(0.0, Some(1));
        let dark: Vec<_> = dark
            .iter()
            .filter(|it| it.part.is_some())
            .map(|it| it.look.color)
            .collect();
        assert!(dark[0] == "#8b93a8" && dark[1] != "#8b93a8");
    }

    #[test]
    fn an_object_is_cut_and_one_sees_that_it_is_full() {
        let scene = of(r#"{"title":"A","ast":{"kind":"puck","r":1,"h":1}}"#);
        let look = Look {
            is_still: true,
            cut: true,
            ..Look::default()
        };
        let all = pieces(&scene, &look);
        let inside = all.iter().filter(|it| it.look == crate::paint::CUT);
        assert_eq!(inside.count(), 1);
        for it in all.iter().filter(|it| it.part.is_some()) {
            let mesh = crate::space::Mesh::of(&it.solid).at(&it.frame);
            assert!(!mesh.faces.is_empty() && mesh.points.iter().all(|it| it[1] > -1e-9));
        }
        // The same said by who wrote it, and what cannot be done with its parts.
        let said = r#"{"ast":{"kind":"puck","r":1,"h":1},"parts":{"explode":0.5,"cutaway":{"axis":"z","at":0.9}}}"#;
        let opens = of(said).opens;
        assert_eq!((opens.apart, opens.cut), (0.5, Some((2, 0.9, 1.0))));
        let wrong = said
            .replace("0.5", "3")
            .replace("\"z\"", "\"w\"")
            .replace("{\"explode", "{\"isolate\":[\"wheel\"],\"explode");
        let wrong = read(&wrong).unwrap_err().join(" / ");
        assert!(
            wrong.contains("explode = 3") && wrong.contains("wheel") && wrong.contains("cutaway"),
            "{wrong}"
        );
    }

    #[test]
    fn each_foot_is_in_the_picture_and_nearer_to_its_own_station() {
        for (layout, many) in [("compact", 8), ("ring", 7), ("wings", 6)] {
            for focal in [0.0, 0.2] {
                let scene = Scene {
                    focal,
                    ..with(layout, many)
                };
                for aspect in [0.8, 1.6, 3.0] {
                    let feet = scene.feet(&Look {
                        aspect,
                        ..Look::default()
                    });
                    assert_eq!(feet.len(), many);
                    for [x, y] in feet {
                        assert!(
                            (0.02..0.98).contains(&x) && (0.02..1.0).contains(&y),
                            "{layout} {aspect}: {x} {y}"
                        );
                    }
                }
            }
        }
    }
}
