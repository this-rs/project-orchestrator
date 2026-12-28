//! What is put in a scene, and how it is given to who draws it: the same form is there once, however many times it is seen.

use crate::space::{ease, span, sub, towards, Frame, Mesh, Solid, STRAIGHT, V3};

/// Behind everything.
pub const BACK: &str = "#0f1117";

/// The colours that a station can have.
pub const TONES: [(&str, &str); 6] = [
    ("green", "#34d399"),
    ("indigo", "#818cf8"),
    ("amber", "#fbbf24"),
    ("red", "#f87171"),
    ("violet", "#a78bfa"),
    ("sky", "#38bdf8"),
];

pub fn tone(name: &str) -> Option<&'static str> {
    TONES.iter().find(|it| it.0 == name).map(|it| it.1)
}

/// The matters that a scene can name. Those of metal shine.
pub const MATTERS: [(&str, &str, bool); 9] = [
    ("porcelain", "#c9cfdf", false),
    ("satin", "#2b3144", false),
    ("graphite", "#48506b", false),
    ("steel", "#7f88a8", true),
    ("steelL", "#a7afca", true),
    ("brass", "#c89a4a", true),
    ("brassL", "#dcb15e", true),
    ("copper", "#b7643a", true),
    ("dark", "#1b1e2b", false),
];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    pub color: &'static str,
    pub is_metal: bool,
    /// From 0, a matter like another, to 1: it is a light. Under 0, light changes nothing to it and it gives none.
    pub glow: f64,
    /// One sees through it: it is there to say where it is.
    pub is_ghost: bool,
}

/// What is not looked at, or not there yet.
pub const GHOST: Look = Look {
    color: "#8b93a8",
    is_metal: false,
    glow: 0.0,
    is_ghost: true,
};
/// The inside of what was cut: the same whatever the light, and no light of its own.
pub const CUT: Look = Look {
    color: "#f0b27a",
    is_metal: false,
    glow: -1.0,
    is_ghost: false,
};

pub fn matter(name: &str) -> Look {
    let known = MATTERS.iter().find(|it| it.0 == name);
    let (_, color, is_metal) = *known.unwrap_or(&MATTERS[0]);
    Look {
        color,
        is_metal,
        glow: 0.0,
        is_ghost: false,
    }
}

pub const fn plain(color: &'static str) -> Look {
    Look {
        color,
        is_metal: false,
        glow: 0.0,
        is_ghost: false,
    }
}

impl Look {
    pub fn glows(self, by: f64) -> Self {
        Self {
            glow: by.clamp(0.0, 1.0),
            ..self
        }
    }
}

#[derive(Debug, Clone)]
pub struct Piece {
    pub solid: Solid,
    pub frame: Frame,
    pub look: Look,
    /// The part of an object that it is of.
    pub part: Option<usize>,
}

/// Where a station is, and how far it is built.
#[derive(Debug, Clone, Copy)]
pub struct Ground {
    pub frame: Frame,
    /// From 0 to 1: what is low comes first.
    pub built: f64,
    /// One sees where what is not there yet will be.
    pub is_planned: bool,
}

/// How high the things of a station are, more or less.
const HIGH: f64 = 2.6;

pub struct Paint {
    pub pieces: Vec<Piece>,
    pub ground: Ground,
    pub part: Option<usize>,
}

impl Paint {
    pub fn new() -> Self {
        Self {
            pieces: Vec::new(),
            ground: Ground {
                frame: Frame::HERE,
                built: 1.0,
                is_planned: false,
            },
            part: None,
        }
    }

    pub fn put(&mut self, solid: Solid, frame: Frame, look: Look) {
        let mut frame = frame;
        let Ground {
            frame: base,
            built,
            is_planned,
        } = self.ground;
        if built < 1.0 {
            // It comes from above, and grows as it comes.
            let high = (sub(frame.at, base.at)[2] / base.size.max(1e-6) / HIGH).clamp(0.0, 1.0);
            let begins = high * 0.68;
            let there = ease(span(built, begins, begins + 0.3));
            if is_planned && there < 0.96 {
                self.pieces.push(Piece {
                    solid: solid.clone(),
                    frame,
                    look: GHOST,
                    part: self.part,
                });
            }
            if there < 0.04 {
                return;
            }
            frame.at[2] += (1.0 - there) * 1.3 * base.size;
            frame.size *= 0.35 + 0.65 * there;
        }
        self.pieces.push(Piece {
            solid,
            frame,
            look,
            part: self.part,
        });
    }

    /// From its lowest corner.
    pub fn slab(&mut self, f: &Frame, at: V3, size: V3, look: Look) {
        let middle = [0, 1, 2].map(|n| at[n] + size[n] / 2.0);
        self.put(Solid::Block(size), f.within(middle, &STRAIGHT), look);
    }

    pub fn puck(&mut self, f: &Frame, [x, y, z]: V3, r: f64, high: f64, look: Look) {
        let middle = [x, y, z + high / 2.0];
        self.put(Solid::Rod(r, high), f.within(middle, &STRAIGHT), look);
    }

    pub fn ball(&mut self, f: &Frame, at: V3, r: f64, look: Look) {
        self.put(Solid::Ball(r), f.within(at, &STRAIGHT), look);
    }

    pub fn tube(&mut self, f: &Frame, from: V3, to: V3, r: f64, look: Look) {
        let along = sub(to, from);
        let long = crate::space::long(along);
        if long > 1e-4 {
            let middle = crate::space::between(from, to, 0.5);
            self.put(Solid::Rod(r, long), f.within(middle, &towards(along)), look);
        }
    }
}

/// The same form, stretched another way, is one form for who draws.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    /// Each is one wide, one deep and one high, around its middle.
    Block,
    Ball,
    Rod,
    Own(Solid),
}

impl Shape {
    fn of(solid: &Solid) -> (Self, V3) {
        match solid {
            Solid::Block(size) => (Self::Block, *size),
            Solid::Ball(r) => (Self::Ball, [2.0 * r; 3]),
            Solid::Rod(r, high) => (Self::Rod, [2.0 * r, 2.0 * r, *high]),
            other => (Self::Own(other.clone()), [1.0; 3]),
        }
    }

    /// Its points, each with where the surface looks there, six numbers for each; and its faces, three points for each,
    /// which turn to the left when one is in front of them.
    pub fn mesh(&self) -> (Vec<f32>, Vec<u32>) {
        let mesh = match self {
            Self::Block => Mesh::of(&Solid::Block([1.0; 3])),
            Self::Ball => Mesh::of(&Solid::Ball(0.5)),
            Self::Rod => Mesh::of(&Solid::Rod(0.5, 1.0)),
            Self::Own(solid) => Mesh::of(solid),
        };
        let looks = mesh.looks();
        let points = mesh.points.iter().zip(&looks);
        let points = points
            .flat_map(|(at, look)| at.iter().chain(look))
            .map(|it| *it as f32);
        (
            points.collect(),
            mesh.faces.iter().flatten().map(|it| *it as u32).collect(),
        )
    }
}

/// How many numbers say one of them: its three rows (a turn, stretched, and a place), then its colour and how much one sees
/// of it, then how much of a light and how much of a metal it is.
pub const ROW: usize = 18;

/// The same form in one place or in many.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub shape: Shape,
    /// One sees through them: they are drawn after the others, and darken nothing.
    pub is_ghost: bool,
    pub rows: Vec<f32>,
}

/// `#rrggbb`, each from 0 to 1.
pub fn written(color: &str) -> [f32; 3] {
    [1, 3, 5].map(|at| {
        let part = color.get(at..at + 2);
        let part = part.and_then(|it| u8::from_str_radix(it, 16).ok());
        f32::from(part.unwrap_or(0)) / 255.0
    })
}

/// The same as light: as it adds up, not as it is written.
pub fn light(color: &str) -> [f32; 3] {
    written(color).map(|part| match part <= 0.04045 {
        true => part / 12.92,
        false => ((part + 0.055) / 1.055).powf(2.4),
    })
}

pub fn groups(pieces: &[Piece]) -> Vec<Group> {
    let mut groups: Vec<Group> = Vec::new();
    for Piece {
        solid, frame, look, ..
    } in pieces
    {
        let (shape, stretch) = Shape::of(solid);
        let same = |it: &Group| it.is_ghost == look.is_ghost && it.shape == shape;
        let n = groups.iter().position(same).unwrap_or_else(|| {
            groups.push(Group {
                shape,
                is_ghost: look.is_ghost,
                rows: Vec::new(),
            });
            groups.len() - 1
        });
        let rows = &mut groups[n].rows;
        for (turn, at) in frame.turn.iter().zip(frame.at) {
            rows.extend(
                turn.iter()
                    .zip(stretch)
                    .map(|(a, b)| (a * b * frame.size) as f32),
            );
            rows.push(at as f32);
        }
        rows.extend(light(look.color));
        rows.push(if look.is_ghost { 0.2 } else { 1.0 });
        rows.extend([look.glow as f32, if look.is_metal { 1.0 } else { 0.0 }]);
    }
    groups.sort_by_key(|it| it.is_ghost);
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_form_in_the_same_matter_is_said_once() {
        let mut paint = Paint::new();
        for n in 0..40 {
            paint.ball(&Frame::HERE, [f64::from(n), 0.0, 0.0], 0.2, matter("steel"));
            paint.slab(
                &Frame::HERE,
                [0.0; 3],
                [1.0, f64::from(n + 1), 1.0],
                matter("dark"),
            );
        }
        paint.put(Solid::Ball(1.0), Frame::HERE, GHOST);
        let groups = groups(&paint.pieces);
        let many: Vec<usize> = groups.iter().map(|it| it.rows.len() / ROW).collect();
        assert_eq!(many, [40, 40, 1]);
        // What one sees through is over what is behind it.
        assert!(groups[2].is_ghost && groups[2].shape == Shape::Ball);
        // The place of the third, and how it is stretched.
        let row = &groups[0].rows[2 * ROW..3 * ROW];
        assert_eq!((row[0], row[3], row[5]), (0.4, 2.0, 0.4));
    }

    #[test]
    fn what_is_low_is_built_first() {
        let mut paint = Paint::new();
        paint.ground.built = 0.35;
        paint.ball(&Frame::HERE, [0.0, 0.0, 0.0], 0.2, matter("steel"));
        paint.ball(&Frame::HERE, [0.0, 0.0, 2.5], 0.2, matter("steel"));
        assert_eq!(paint.pieces.len(), 1);
    }
}
