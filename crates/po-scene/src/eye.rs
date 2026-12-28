//! From where a scene is seen, and from where its light comes.

use crate::opens::bounds;
use crate::paint::{groups, Group, Piece};
use crate::space::{add, between, cross, dot, long, times, V3};
use crate::stage::{middle, Flat, Look, TALL, WIDE};

/// The way that the light of the lamp comes from: over the left shoulder of who looks.
const LAMP: V3 = [0.62, -0.5, 1.0];

/// All that is to be drawn, for who draws it. The matrices are column by column.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub groups: Vec<Group>,
    /// From a place to the picture: what is seen goes from -1 to 1 in each way.
    pub seen: [f32; 16],
    /// The same from the lamp: what is behind something there is in its shadow.
    pub lit: [f32; 16],
    /// The way of the lamp, and that of who looks.
    pub lamp: [f32; 3],
    pub from: [f32; 3],
}

/// The eye: its way, its right and its up, what it looks at, and how far one sees on each side.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Eye {
    from: V3,
    right: V3,
    up: V3,
    middle: V3,
    wide: f64,
    tall: f64,
    /// How open it is, in degrees; none when what is far is as big as what is near.
    open: Option<f64>,
    /// How far from the middle the light has to go.
    reach: f64,
}

/// Four rows: what each number of the picture takes from a place.
fn matrix(rows: [[f64; 4]; 4]) -> [f32; 16] {
    let mut out = [0.0; 16];
    for (r, row) in rows.iter().enumerate() {
        for (c, it) in row.iter().enumerate() {
            out[c * 4 + r] = *it as f32;
        }
    }
    out
}

/// How far a place is along a way, from another place, by so much.
fn along(way: V3, from: V3, by: f64) -> [f64; 4] {
    let [x, y, z] = times(way, by);
    [x, y, z, -dot(way, from) * by]
}

impl Eye {
    /// All of these are seen, and nothing is lost around them.
    fn new(corners: &[V3], focal: f64, look: &Look) -> Self {
        let (s, c) = (0.36 + look.around).sin_cos();
        let (high, flat) = (0.56 + look.over).clamp(0.08, 1.45).sin_cos();
        // To the right is where `x` goes down, and to us where `y` does.
        let (right, up) = ([-c, s, 0.0], [s * high, c * high, flat]);
        let ends = |way: V3| {
            let all = corners.iter().map(|it| dot(*it, way));
            all.fold((f64::MAX, f64::MIN), |(a, b), it| (a.min(it), b.max(it)))
        };
        let ((left, far), (low, top)) = (ends(right), ends(up));
        let by = 1.03 / look.closer.clamp(0.4, 6.0);
        let (wide, tall) = ((far - left) / 2.0 * by, (top - low) / 2.0 * by);
        let focal = match look.is_deep {
            None => focal,
            Some(true) => focal.max(0.14),
            Some(false) => 0.0,
        };
        let reach = corners.iter().map(|it| long(*it)).fold(1.0, f64::max);
        Self {
            from: [-s * flat, -c * flat, high],
            right,
            up,
            middle: add(
                times(right, (left + far) / 2.0 + look.aside[0] * wide),
                times(up, (low + top) / 2.0 + look.aside[1] * tall),
            ),
            wide,
            tall,
            open: (focal > 0.0).then_some(12.0 + focal * 120.0),
            reach: reach + 0.5,
        }
    }

    /// Over stations: their machines, and the board that they are on.
    pub fn over(places: &[Flat], focal: f64, look: &Look) -> Self {
        const SIDES: [Flat; 4] = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
        let mut corners = Vec::new();
        for it in places {
            let [x, y, _] = middle(*it);
            // Higher, a machine is not as wide.
            for (wide, z) in [(WIDE, -0.1), (1.2, TALL)] {
                corners.extend(SIDES.map(|[a, b]| [x + a * wide, y + b * wide, z]));
            }
        }
        let far = |n: usize| places.iter().map(|it| it[n].abs()).fold(0.0, f64::max) + WIDE + 0.4;
        corners.extend(SIDES.map(|[a, b]| [a * far(0), b * far(1), -0.2]));
        Self::new(&corners, focal, look)
    }

    pub fn on(pieces: &[Piece], focal: f64, look: &Look) -> Self {
        let (low, high) = bounds(pieces).unwrap_or(([-1.0; 3], [1.0; 3]));
        let corner = |n: usize| [0, 1, 2].map(|k| if n >> k & 1 == 0 { low[k] } else { high[k] });
        Self::new(&(0..8).map(corner).collect::<Vec<_>>(), focal, look)
    }

    /// As near as all of these allow, in a picture of this shape: what is near is bigger, so that the middle of what one
    /// sees is not the middle of them. One comes closer without moving, so as not to end inside of them.
    pub fn around(corners: &[V3], look: &Look) -> Self {
        const FIT: [f64; 2] = [0.96, 0.92];
        let still = Look {
            closer: 1.0,
            aside: [0.0; 2],
            ..*look
        };
        let mut eye = Self::new(corners, 0.18, &still);
        let aspect = look.aspect.max(0.1);
        eye.tall = eye.halves(aspect)[1];
        for _ in 0..6 {
            eye.wide = eye.tall * aspect;
            let rows = eye.rows(aspect);
            let all = corners.iter().map(|it| Self::projected(&rows, *it));
            let ends = all.fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |it, [x, y]| {
                [it[0].min(x), it[1].min(y), it[2].max(x), it[3].max(y)]
            });
            let aside = times(eye.right, (ends[0] + ends[2] - 1.0) * eye.wide);
            let above = times(eye.up, (1.0 - ends[1] - ends[3]) * eye.tall);
            eye.middle = add(eye.middle, add(aside, above));
            eye.tall *= ((ends[2] - ends[0]) / FIT[0]).max((ends[3] - ends[1]) / FIT[1]);
        }
        let closer = look.closer.clamp(0.4, 6.0);
        eye.tall /= closer;
        eye.wide = eye.tall * aspect;
        let narrow = |open: f64| {
            let half = (open / 2.0).to_radians().tan() / closer;
            2.0 * half.atan().to_degrees()
        };
        eye.open = eye.open.map(narrow);
        let aside = times(eye.right, look.aside[0] * eye.wide);
        eye.middle = add(
            eye.middle,
            add(aside, times(eye.up, look.aside[1] * eye.tall)),
        );
        eye
    }

    /// On its way from one place to another.
    pub fn towards(self, to: Self, t: f64) -> Self {
        let go = |a: f64, b: f64| a + (b - a) * t;
        Self {
            middle: between(self.middle, to.middle, t),
            wide: go(self.wide, to.wide),
            tall: go(self.tall, to.tall),
            reach: self.reach.max(to.reach),
            ..to
        }
    }

    /// Half of what one sees, from side to side and from top to bottom, in a picture of this shape.
    fn halves(&self, aspect: f64) -> Flat {
        let tall = self.tall.max(self.wide / aspect.max(0.1));
        [tall * aspect.max(0.1), tall]
    }

    /// How far it is from what it looks at.
    fn far(&self, aspect: f64) -> f64 {
        match self.open {
            Some(open) => self.halves(aspect)[1] / (open / 2.0).to_radians().tan() + 3.0,
            None => 40.0,
        }
    }

    fn rows(&self, aspect: f64) -> [[f64; 4]; 4] {
        let [wide, tall] = self.halves(aspect);
        let (far, deep) = (self.far(aspect), 2.0 * self.reach + 10.0);
        let towards = along(self.from, self.middle, 1.0);
        if self.open.is_none() {
            return [
                along(self.right, self.middle, 1.0 / wide),
                along(self.up, self.middle, 1.0 / tall),
                towards.map(|it| -it / deep),
                [0.0, 0.0, 0.0, 1.0],
            ];
        }
        // How far each place is from us: what is nearer is bigger. What is looked at is as big as without that.
        let away = [-towards[0], -towards[1], -towards[2], far - towards[3]];
        let (near, end) = ((far - deep).max(0.1), far + deep);
        let (a, b) = (
            (end + near) / (end - near),
            -2.0 * end * near / (end - near),
        );
        let depth = [away[0] * a, away[1] * a, away[2] * a, away[3] * a + b];
        let at = far - 3.0;
        [
            along(self.right, self.middle, at / wide),
            along(self.up, self.middle, at / tall),
            depth,
            away,
        ]
    }

    /// What is behind a place of the picture: from where one looks, and which way.
    pub fn ray(&self, [x, y]: Flat, aspect: f64) -> (V3, V3) {
        let [wide, tall] = self.halves(aspect);
        let far = self.far(aspect);
        // At what is looked at, one sees as much as without what is near being bigger.
        let by = if self.open.is_some() {
            far / (far - 3.0)
        } else {
            1.0
        };
        let there = add(
            times(self.right, (2.0 * x - 1.0) * wide * by),
            times(self.up, (1.0 - 2.0 * y) * tall * by),
        );
        match self.open {
            Some(_) => {
                let from = times(self.from, far);
                (add(self.middle, from), add(there, times(from, -1.0)))
            }
            None => (
                add(add(self.middle, there), times(self.from, far)),
                times(self.from, -1.0),
            ),
        }
    }

    /// Where a place is in the picture: from its left and from its top, 1 being all of it.
    pub fn place(&self, v: V3, aspect: f64) -> Flat {
        Self::projected(&self.rows(aspect), v)
    }

    fn projected(rows: &[[f64; 4]; 4], v: V3) -> Flat {
        let [x, y, _, w] = rows.map(|it| it[0] * v[0] + it[1] * v[1] + it[2] * v[2] + it[3]);
        [(x / w + 1.0) / 2.0, (1.0 - y / w) / 2.0]
    }

    /// Where the foot of a station is in the picture: just before it, on the side of who looks.
    pub fn foot(&self, station: Flat, aspect: f64) -> Flat {
        let to_us = [self.from[0], self.from[1], 0.0];
        let to_us = times(to_us, (WIDE + 0.1) / long(to_us));
        self.place(add(middle(station), to_us), aspect)
    }

    pub fn picture(&self, pieces: &[Piece], look: &Look) -> Picture {
        let lamp = times(LAMP, 1.0 / long(LAMP));
        let right = cross([0.0, 0.0, 1.0], lamp);
        let right = times(right, 1.0 / long(right));
        let up = cross(lamp, right);
        let r = self.reach;
        let lit = [
            along(right, [0.0; 3], 1.0 / r),
            along(up, [0.0; 3], 1.0 / r),
            along(lamp, [0.0; 3], -1.0 / r),
            [0.0, 0.0, 0.0, 1.0],
        ];
        Picture {
            groups: groups(pieces),
            seen: matrix(self.rows(look.aspect)),
            lit: matrix(lit),
            lamp: lamp.map(|it| it as f32),
            from: self.from.map(|it| it as f32),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::sub;

    #[test]
    fn what_is_on_the_right_and_what_is_high_are_there_in_the_picture() {
        for focal in [0.0, 0.2] {
            let look = Look::default();
            let eye = Eye::over(&[[-4.0, 0.0], [4.0, 0.0]], focal, &look);
            let at = |place: Flat, z: f64| eye.place(add(middle(place), [0.0, 0.0, z]), 2.0);
            assert!(at([4.0, 0.0], 0.0)[0] > at([-4.0, 0.0], 0.0)[0] + 0.3);
            assert!(at([0.0, 0.0], 2.0)[1] < at([0.0, 0.0], 0.0)[1] - 0.05);
            // What is away is higher.
            assert!(at([0.0, 3.0], 0.0)[1] < at([0.0, -3.0], 0.0)[1]);
            // What is before something hides it.
            let deep = |place: Flat| {
                let v = middle(place);
                let row = eye.rows(2.0).map(|it| it[0] * v[0] + it[1] * v[1] + it[3]);
                row[2] / row[3]
            };
            assert!(deep([0.0, -3.0]) < deep([0.0, 3.0]));
            assert!(deep([0.0, -3.0]) > -1.0 && deep([0.0, 3.0]) < 1.0);
        }
    }

    #[test]
    fn half_way_is_between_both() {
        let look = Look::default();
        let (a, b) = (
            Eye::over(&[[0.0, 0.0]], 0.0, &look),
            Eye::over(&[[0.0, 0.0], [9.0, 0.0]], 0.0, &look),
        );
        let half = a.towards(b, 0.5);
        assert!(half.wide > a.wide && half.wide < b.wide);
        assert_eq!(a.towards(b, 1.0).wide, b.wide);
        assert!(long(sub(a.towards(b, 0.0).middle, a.middle)) < 1e-9);
    }
}
