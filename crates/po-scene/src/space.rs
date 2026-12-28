//! Places, turns and solids. A station has its own directions: `x` goes to the left of who looks, `-y` comes to them, `z`
//! goes up. What is drawn has others, `y` up: the passage from one to the other is made once, when a solid is put.

use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

pub type V3 = [f64; 3];
/// By rows.
pub type M3 = [[f64; 3]; 3];

pub const STRAIGHT: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn times(a: V3, k: f64) -> V3 {
    a.map(|it| it * k)
}

pub fn long(a: V3) -> f64 {
    a.iter().map(|it| it * it).sum::<f64>().sqrt()
}

/// From one place to another one.
pub fn between(a: V3, b: V3, t: f64) -> V3 {
    add(a, times(sub(b, a), t))
}

pub fn through(m: &M3, v: V3) -> V3 {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

pub fn then(a: &M3, b: &M3) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for (row, out) in a.iter().zip(&mut out) {
        for (n, out) in out.iter_mut().enumerate() {
            *out = (0..3).map(|k| row[k] * b[k][n]).sum();
        }
    }
    out
}

pub fn round_x(a: f64) -> M3 {
    let (s, c) = a.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]
}

pub fn round_y(a: f64) -> M3 {
    let (s, c) = a.sin_cos();
    [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]
}

pub fn round_z(a: f64) -> M3 {
    let (s, c) = a.sin_cos();
    [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
}

/// The turn that brings `z` on this direction.
pub fn towards(d: V3) -> M3 {
    let z = times(d, 1.0 / long(d).max(1e-9));
    let side = if z[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let x = cross(side, z);
    let x = times(x, 1.0 / long(x).max(1e-9));
    let y = cross(z, x);
    [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]]
}

/// Slow, fast, slow.
pub fn ease(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How far `t` is between two moments.
pub fn span(t: f64, from: f64, to: f64) -> f64 {
    ((t - from) / (to - from)).clamp(0.0, 1.0)
}

/// Where something is, how it is turned, and how big it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    pub at: V3,
    pub turn: M3,
    pub size: f64,
}

impl Frame {
    pub const HERE: Self = Self {
        at: [0.0; 3],
        turn: STRAIGHT,
        size: 1.0,
    };

    pub fn place(&self, v: V3) -> V3 {
        add(self.at, times(through(&self.turn, v), self.size))
    }

    pub fn within(&self, at: V3, turn: &M3) -> Self {
        Self {
            at: self.place(at),
            turn: then(&self.turn, turn),
            size: self.size,
        }
    }

    pub fn sized(self, by: f64) -> Self {
        Self {
            size: self.size * by,
            ..self
        }
    }
}

/// A form, around its own middle for a box, a ball and a rod; from its base for one that is turned or pushed.
#[derive(Debug, Clone, PartialEq)]
pub enum Solid {
    /// Its size along `x`, `y` and `z`.
    Block(V3),
    Ball(f64),
    /// Its radius, and how long it is along `z`.
    Rod(f64, f64),
    /// The same with round ends, which add to it.
    Pill(f64, f64),
    /// What turns around `z`: how far from it, and how high. In so many faces.
    Turned(Vec<[f64; 2]>, usize),
    /// A ring of this radius, as thick as this.
    Torus(f64, f64, usize),
    /// A flat outline and its hole, pushed up by so much.
    Pushed(Vec<[f64; 2]>, Vec<[f64; 2]>, f64),
    /// What is left of another one.
    Shaped(Mesh),
}

/// The points of a form and its faces, three points each, as one sees them from outside.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Mesh {
    pub points: Vec<V3>,
    pub faces: Vec<[usize; 3]>,
}

impl Mesh {
    /// Four points in their order: those of a face are its own, and it looks flat.
    fn four(&mut self, four: [V3; 4]) {
        let n = self.points.len();
        self.points.extend(four);
        self.faces.extend([[n, n + 1, n + 2], [n, n + 2, n + 3]]);
    }

    fn three(&mut self, three: [V3; 3]) {
        let n = self.points.len();
        self.points.extend(three);
        self.faces.push([n, n + 1, n + 2]);
    }

    fn turned(outline: &[[f64; 2]], sides: usize) -> Self {
        let mut out = Self::default();
        let at = |[r, z]: [f64; 2], n: usize| {
            let (s, c) = (n as f64 / sides as f64 * TAU).sin_cos();
            [r * c, r * s, z]
        };
        for n in 0..sides {
            for two in outline.windows(2) {
                let (low, high) = (two[0], two[1]);
                match (low[0] < 1e-6, high[0] < 1e-6) {
                    (true, true) => {}
                    (true, false) => out.three([at(low, n), at(high, n + 1), at(high, n)]),
                    (false, true) => out.three([at(low, n), at(low, n + 1), at(high, n)]),
                    _ => out.four([at(low, n), at(low, n + 1), at(high, n + 1), at(high, n)]),
                }
            }
        }
        out
    }

    fn torus(r: f64, thick: f64, sides: usize) -> Self {
        const ROUND: usize = 16;
        let mut out = Self::default();
        let at = |n: usize, k: usize| {
            let (s, c) = (n as f64 / sides as f64 * TAU).sin_cos();
            let (up, far) = (k as f64 / ROUND as f64 * TAU).sin_cos();
            let far = r + thick * far;
            [far * c, far * s, thick * up]
        };
        for n in 0..sides {
            for k in 0..ROUND {
                out.four([at(n, k), at(n + 1, k), at(n + 1, k + 1), at(n, k + 1)]);
            }
        }
        out
    }

    fn pushed(outline: &[[f64; 2]], hole: &[[f64; 2]], high: f64) -> Self {
        let mut out = Self::default();
        let outline = wound(outline, true);
        let hole = wound(hole, false);
        let low = |p: [f64; 2]| [p[0], p[1], 0.0];
        let up = |p: [f64; 2]| [p[0], p[1], high];
        for around in [&outline, &hole] {
            for (n, a) in around.iter().enumerate() {
                let b = around[(n + 1) % around.len()];
                out.four([low(*a), low(b), up(b), up(*a)]);
            }
        }
        for [a, b, c] in triangles(&bridged(&outline, &hole)) {
            out.three([up(a), up(b), up(c)]);
            out.three([low(a), low(c), low(b)]);
        }
        out
    }

    pub fn of(solid: &Solid) -> Self {
        const SIDES: usize = 32;
        // Part of a circle around a place of the middle line, from an angle to another one.
        let arc = |r: f64, high: f64, from: f64, to: f64| {
            (0..=12).map(move |n| {
                let (s, c) = (from + (to - from) * f64::from(n) / 12.0).sin_cos();
                [r * c, high + r * s]
            })
        };
        match solid {
            Solid::Block([w, d, h]) => {
                let (x, y) = (w / 2.0, d / 2.0);
                let mut out = Self::pushed(&[[-x, -y], [x, -y], [x, y], [-x, y]], &[], *h);
                out.points.iter_mut().for_each(|it| it[2] -= h / 2.0);
                out
            }
            Solid::Ball(r) => {
                let half = arc(*r, 0.0, -PI / 2.0, PI / 2.0);
                Self::turned(&half.collect::<Vec<_>>(), SIDES)
            }
            Solid::Rod(r, high) => {
                let z = high / 2.0;
                Self::turned(&[[0.0, -z], [*r, -z], [*r, z], [0.0, z]], SIDES)
            }
            Solid::Pill(r, high) => {
                let low = arc(*r, -high / 2.0, -PI / 2.0, 0.0);
                let all = low.chain(arc(*r, high / 2.0, 0.0, PI / 2.0));
                Self::turned(&all.collect::<Vec<_>>(), SIDES)
            }
            Solid::Turned(outline, sides) => Self::turned(outline, *sides),
            Solid::Torus(r, thick, sides) => Self::torus(*r, *thick, *sides),
            Solid::Pushed(outline, hole, high) => Self::pushed(outline, hole, *high),
            Solid::Shaped(it) => it.clone(),
        }
    }

    /// Where the surface looks at each point: round where its faces turn a little, and sharp at an edge.
    pub fn looks(&self) -> Vec<V3> {
        const TURN: f64 = 0.72;
        let key = |v: &V3| v.map(|it| (it * 1e5).round() as i64);
        // As long as its face is large: a small one says less.
        let across = |[a, b, c]: &[usize; 3]| {
            let [a, b, c] = [a, b, c].map(|n| self.points[*n]);
            cross(sub(b, a), sub(c, a))
        };
        let mut around: HashMap<[i64; 3], Vec<V3>> = HashMap::new();
        let mut own = vec![[0.0; 3]; self.points.len()];
        for face in &self.faces {
            let look = across(face);
            for n in face {
                around.entry(key(&self.points[*n])).or_default().push(look);
                own[*n] = add(own[*n], look);
            }
        }
        let one = |v: V3| times(v, 1.0 / long(v).max(1e-12));
        let points = self.points.iter().zip(own);
        let looks = points.map(|(at, own)| {
            let own = one(own);
            let all = around.get(&key(at)).into_iter().flatten();
            let near = all.filter(|it| dot(one(**it), own) > TURN);
            one(near.fold([0.0; 3], |a, it| add(a, *it)))
        });
        looks.collect()
    }

    /// Where it is, once it is put there.
    pub fn at(mut self, frame: &Frame) -> Self {
        self.points.iter_mut().for_each(|it| *it = frame.place(*it));
        self
    }

    /// What is left of it on one side of a plane, open where it was cut: where `side` times how far it is past `at` is not
    /// more than 0.
    pub fn cut(&self, axis: usize, at: f64, side: f64) -> Self {
        let mut out = Self::default();
        for face in &self.faces {
            let three = face.map(|n| self.points[n]);
            let mut left = Vec::with_capacity(4);
            for (n, a) in three.iter().enumerate() {
                let b = three[(n + 1) % 3];
                let (from, to) = ((a[axis] - at) * side, (b[axis] - at) * side);
                if from <= 0.0 {
                    left.push(*a);
                }
                if from * to < 0.0 {
                    left.push(between(*a, b, from / (from - to)));
                }
            }
            match left[..] {
                [a, b, c] => out.three([a, b, c]),
                [a, b, c, d] => out.four([a, b, c, d]),
                _ => {}
            }
        }
        out
    }

    /// The same, seen from inside.
    pub fn inside(mut self) -> Self {
        self.faces.iter_mut().for_each(|it| it.swap(1, 2));
        self
    }
}

/// Twice the area that it goes round, positive when it turns to the left.
fn area(all: &[[f64; 2]]) -> f64 {
    let next = all.iter().cycle().skip(1);
    all.iter()
        .zip(next)
        .map(|(a, b)| a[0] * b[1] - b[0] * a[1])
        .sum()
}

fn wound(all: &[[f64; 2]], to_the_left: bool) -> Vec<[f64; 2]> {
    let mut all = all.to_vec();
    if (area(&all) > 0.0) != to_the_left {
        all.reverse();
    }
    all
}

/// One outline for both: it goes to the hole, round it, and comes back by the same way.
fn bridged(outline: &[[f64; 2]], hole: &[[f64; 2]]) -> Vec<[f64; 2]> {
    if hole.is_empty() {
        return outline.to_vec();
    }
    let far = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    let all = outline.iter().enumerate();
    let pairs = all.flat_map(|(n, a)| {
        hole.iter()
            .enumerate()
            .map(move |(k, b)| (n, k, far(*a, *b)))
    });
    let nearest = pairs.min_by(|a, b| a.2.total_cmp(&b.2));
    let Some((n, k, _)) = nearest else {
        return outline.to_vec();
    };
    let round = (0..=hole.len()).map(|it| hole[(k + it) % hole.len()]);
    let mut out = outline[..=n].to_vec();
    out.extend(round);
    out.extend(&outline[n..]);
    out
}

/// By cutting the ears off, one after the other.
fn triangles(outline: &[[f64; 2]]) -> Vec<[[f64; 2]; 3]> {
    let turn = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let mut left: Vec<[f64; 2]> = outline.to_vec();
    let mut out = Vec::new();
    while left.len() > 3 {
        let n = left.len();
        let is_an_ear = |k: &usize| {
            let (a, b, c) = (left[(k + n - 1) % n], left[*k], left[(k + 1) % n]);
            let is_in = |p: &[f64; 2]| {
                let is_a_corner = [a, b, c].contains(p);
                !is_a_corner
                    && turn(a, b, *p) >= 0.0
                    && turn(b, c, *p) >= 0.0
                    && turn(c, a, *p) >= 0.0
            };
            turn(a, b, c) > 1e-12 && !left.iter().any(is_in)
        };
        // An outline that crosses itself has none any more: what is left is not cut.
        let Some(k) = (0..n).find(is_an_ear) else {
            let flat = (0..n)
                .find(|k| turn(left[(k + n - 1) % n], left[*k], left[(k + 1) % n]).abs() <= 1e-12);
            match flat {
                Some(k) => {
                    left.remove(k);
                    continue;
                }
                None => break,
            }
        };
        out.push([left[(k + n - 1) % n], left[k], left[(k + 1) % n]]);
        left.remove(k);
    }
    if let [a, b, c] = left[..] {
        out.push([a, b, c]);
    }
    out
}

/// Degrees, as a scene says them.
pub fn turn_of([x, y, z]: V3) -> M3 {
    let [x, y, z] = [x, y, z].map(|it| it * PI / 180.0);
    then(&then(&round_z(z), &round_y(y)), &round_x(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_direction_is_reached_and_nothing_is_stretched() {
        for d in [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.3, -2.0, 0.5],
            [0.0, 0.0, -1.0],
        ] {
            let m = towards(d);
            let z = through(&m, [0.0, 0.0, long(d)]);
            assert!(long(sub(z, d)) < 1e-9, "{d:?}");
            let back = then(
                &[
                    [m[0][0], m[1][0], m[2][0]],
                    [m[0][1], m[1][1], m[2][1]],
                    [m[0][2], m[1][2], m[2][2]],
                ],
                &m,
            );
            assert!((0..3).all(|n| (back[n][n] - 1.0).abs() < 1e-9));
        }
    }

    #[test]
    fn an_outline_is_all_covered_and_its_hole_is_not() {
        let square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let hole = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
        let covers = |all: Vec<[[f64; 2]; 3]>| all.iter().map(|it| area(it)).sum::<f64>() / 2.0;
        assert!((covers(triangles(&square)) - 4.0).abs() < 1e-9);
        let both = bridged(&wound(&square, true), &wound(&hole, false));
        assert!((covers(triangles(&both)) - 3.0).abs() < 1e-9);
        // Whichever way it is given.
        let mut other = square;
        other.reverse();
        let mesh = Mesh::pushed(&other, &[], 1.0);
        assert_eq!(mesh.faces.len(), 4 * 2 + 2 * 2);
    }

    /// From outside, the points of a face turn to the left: what it goes round is on the good side.
    #[test]
    fn faces_look_outside() {
        let volume = |mesh: &Mesh| {
            let one = |it: &[usize; 3]| {
                let [a, b, c] = it.map(|n| mesh.points[n]);
                let up = cross(b, c);
                (a[0] * up[0] + a[1] * up[1] + a[2] * up[2]) / 6.0
            };
            mesh.faces.iter().map(one).sum::<f64>()
        };
        let cone = Mesh::turned(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], 48);
        assert!((volume(&cone) - PI / 3.0).abs() < 0.02, "{}", volume(&cone));
        let ring = Mesh::torus(1.0, 0.2, 48);
        assert!(
            (volume(&ring) - 2.0 * PI * PI * 0.04).abs() < 0.06,
            "{}",
            volume(&ring)
        );
        let square = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        assert!((volume(&Mesh::pushed(&square, &[], 0.5)) - 2.0).abs() < 1e-9);
    }

    /// Six times what is in it, when it is closed.
    fn volume(mesh: &Mesh) -> f64 {
        let one = |[a, b, c]: &[usize; 3]| {
            let [a, b, c] = [a, b, c].map(|n| mesh.points[*n]);
            a[0] * (b[1] * c[2] - b[2] * c[1])
                + a[1] * (b[2] * c[0] - b[0] * c[2])
                + a[2] * (b[0] * c[1] - b[1] * c[0])
        };
        mesh.faces.iter().map(one).sum::<f64>() / 6.0
    }

    #[test]
    fn each_solid_has_faces_that_close_it() {
        let near = |solid: Solid, expected: f64| {
            let it = volume(&Mesh::of(&solid));
            assert!(
                (it - expected).abs() < 0.04 * expected,
                "{solid:?}: {it}, {expected}"
            );
        };
        near(Solid::Block([1.0, 2.0, 3.0]), 6.0);
        near(Solid::Ball(1.0), 4.0 / 3.0 * PI);
        near(Solid::Rod(1.0, 2.0), 2.0 * PI);
        near(Solid::Pill(1.0, 2.0), 2.0 * PI + 4.0 / 3.0 * PI);
        near(Solid::Torus(2.0, 0.5, 48), TAU * 2.0 * PI * 0.25);
    }

    #[test]
    fn half_of_a_solid_is_left_when_it_is_cut() {
        let ball = Mesh::of(&Solid::Ball(1.0));
        let frame = Frame {
            at: [5.0, 0.0, 0.0],
            ..Frame::HERE
        };
        let half = ball.clone().at(&frame).cut(0, 5.0, 1.0);
        assert!(half.points.iter().all(|it| it[0] < 5.0 + 1e-9));
        assert!(half.faces.len() > ball.faces.len() / 3);
        // Nothing of it is on the other side, and all of it when the plane is past it.
        assert!(ball.cut(2, -2.0, 1.0).faces.is_empty());
        assert_eq!(ball.cut(2, -2.0, -1.0).faces.len(), ball.faces.len());
    }

    #[test]
    fn a_ball_is_round_and_a_block_has_edges() {
        let ball = Mesh::of(&Solid::Ball(2.0));
        for (at, look) in ball.points.iter().zip(ball.looks()) {
            assert!(dot(times(*at, 0.5), look) > 0.99, "{at:?} {look:?}");
        }
        for look in Mesh::of(&Solid::Block([1.0, 2.0, 3.0])).looks() {
            let far = look.iter().map(|it| it.abs()).fold(0.0, f64::max);
            assert!((far - 1.0).abs() < 1e-9);
        }
    }
}
