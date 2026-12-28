//! How big a thing is, and how one looks into it: its parts away from each other, one of them alone, or its half in front taken
//! away.

use crate::paint::{Paint, Piece, BACK, CUT, GHOST};
use crate::space::{add, sub, times, Frame, Mesh, Solid, V3};
use crate::tree::{Node, When};

/// The lowest and the highest place of a solid, where it is made.
fn room(solid: &Solid) -> (V3, V3) {
    let around = |r: f64, low: f64, high: f64| ([-r, -r, low], [r, r, high]);
    match solid {
        Solid::Block(size) => (size.map(|it| -it / 2.0), size.map(|it| it / 2.0)),
        Solid::Ball(r) => around(*r, -r, *r),
        Solid::Rod(r, high) => around(*r, -high / 2.0, high / 2.0),
        Solid::Pill(r, high) => around(*r, -high / 2.0 - r, high / 2.0 + r),
        Solid::Torus(r, thick, _) => around(r + thick, -thick, *thick),
        Solid::Turned(all, _) => {
            let r = all.iter().map(|it| it[0].abs()).fold(0.0, f64::max);
            let (low, high) = ends(all.iter().map(|it| [it[1]; 3]));
            around(r, low[2], high[2])
        }
        Solid::Pushed(all, _, high) => ends(
            all.iter()
                .flat_map(|it| [[it[0], it[1], 0.0], [it[0], it[1], *high]]),
        ),
        Solid::Shaped(mesh) => ends(mesh.points.iter().copied()),
    }
}

fn ends(all: impl Iterator<Item = V3>) -> (V3, V3) {
    let none = ([f64::MAX; 3], [f64::MIN; 3]);
    all.fold(none, |(low, high), it| {
        (
            [0, 1, 2].map(|n| low[n].min(it[n])),
            [0, 1, 2].map(|n| high[n].max(it[n])),
        )
    })
}

/// The same, where it is.
fn placed(it: &Piece) -> (V3, V3) {
    let (low, high) = room(&it.solid);
    ends((0..8).map(|n| {
        let corner = [0, 1, 2].map(|k| if n >> k & 1 == 0 { low[k] } else { high[k] });
        it.frame.place(corner)
    }))
}

/// The lowest and the highest place of all of it.
pub fn bounds(pieces: &[Piece]) -> Option<(V3, V3)> {
    let all = pieces.iter().map(placed);
    (!pieces.is_empty()).then(|| ends(all.flat_map(|(low, high)| [low, high])))
}

/// An object as it was described can be as small as a coin or as big as a house: on its base it is neither.
pub fn fits(tree: &Node, is_bare: bool) -> f64 {
    let mut p = Paint::new();
    let still = When {
        cycle: 0.0,
        turn: 0.0,
        lit: 1.0,
        accent: BACK,
    };
    tree.put(&mut p, &Frame::HERE, &still, false);
    let Some((low, high)) = bounds(&p.pieces).filter(|_| !is_bare) else {
        return 1.0;
    };
    let wide = [low[0], low[1], high[0], high[1]]
        .iter()
        .fold(0.1_f64, |a, it| a.max(it.abs()));
    (1.5 / wide).min(2.7 / high[2].max(0.1)).clamp(0.1, 1.7)
}

/// How one looks into an object.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Opens {
    /// From 0 to 1, how far its parts are from each other.
    pub apart: f64,
    /// The parts that are looked at: the others are there without hiding anything. None of them: all are.
    pub only: Vec<usize>,
    /// Along which axis it is cut, where, and which side is taken away: 1 the one past it, -1 the other one.
    pub cut: Option<(usize, f64, f64)>,
}

fn middle_of(all: &[V3]) -> V3 {
    let sum = all.iter().fold([0.0; 3], |a, it| add(a, *it));
    times(sum, 1.0 / all.len().max(1) as f64)
}

/// Without what is on one side of a plane. One sees what a thing is made of where it was cut.
fn cut(pieces: Vec<Piece>, (axis, at, side): (usize, f64, f64)) -> Vec<Piece> {
    let mut out = Vec::with_capacity(pieces.len());
    for it in pieces {
        let (low, high) = placed(&it);
        let (a, b) = ((low[axis] - at) * side, (high[axis] - at) * side);
        if a.max(b) <= 0.0 {
            out.push(it);
            continue;
        }
        if a.min(b) >= 0.0 {
            continue;
        }
        let mut left = Mesh::of(&it.solid).at(&it.frame).cut(axis, at, side);
        if left.faces.is_empty() {
            continue;
        }
        let middle = middle_of(&left.points);
        left.points
            .iter_mut()
            .for_each(|point| *point = sub(*point, middle));
        let frame = Frame {
            at: middle,
            ..Frame::HERE
        };
        // Through the hole one sees its other side from inside, all of one colour: it looks full.
        // Its lowest face is where the highest one of what it stands on is: a little higher, it is the one that is seen.
        let inside = Piece {
            solid: Solid::Shaped(left.clone().inside()),
            frame: Frame {
                at: add(middle, [0.0, 0.0, 0.004]),
                ..Frame::HERE
            },
            look: CUT,
            part: it.part,
        };
        out.push(Piece {
            solid: Solid::Shaped(left),
            frame,
            ..it
        });
        out.push(inside);
    }
    out
}

/// An object as it is looked into.
pub fn opened(pieces: Vec<Piece>, how: &Opens) -> Vec<Piece> {
    let Some((low, high)) = bounds(&pieces) else {
        return pieces;
    };
    let middle = times(add(low, high), 0.5);
    let feet = low[2];
    let mut pieces = match how.cut {
        Some(plane) => cut(pieces, plane),
        None => pieces,
    };
    let parts = pieces
        .iter()
        .filter_map(|it| it.part)
        .max()
        .map_or(0, |it| it + 1);
    for part in 0..parts {
        let own = pieces.iter().filter(|it| it.part == Some(part));
        let own: Vec<V3> = own.map(|it| it.frame.at).collect();
        if own.is_empty() {
            continue;
        }
        let by = times(sub(middle_of(&own), middle), how.apart * 1.1);
        let is_hidden = !how.only.is_empty() && !how.only.contains(&part);
        for it in pieces.iter_mut().filter(|it| it.part == Some(part)) {
            it.frame.at = add(it.frame.at, by);
            if is_hidden {
                it.look = GHOST;
            }
        }
    }
    // It stands where it stood.
    let sinks = bounds(&pieces).map_or(0.0, |(low, _)| (feet - low[2]).max(0.0));
    pieces.iter_mut().for_each(|it| it.frame.at[2] += sinks);
    pieces
}
