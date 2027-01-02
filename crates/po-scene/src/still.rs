//! A scene as a picture, without a browser: for whoever wrote it to look at it before anybody else does.
//!
//! It is lit as on the screens (`front/src/ui/scene/solid.frag`), without the halo of what gives light. Names are not written
//! on it, which would take the letters of every language: each has a number, and they are told apart.

use crate::structure::Structure;
use crate::{Look, Picture, Scene, Show, BACK, ROW};

type V3 = [f32; 3];

/// How many points the light of the lamp is looked at with, on each side.
const SHADOW: usize = 1536;
/// Each point is made of so many, on each side.
const FINE: usize = 2;
/// A scene is as wide as in a conversation.
pub const SIZE: [usize; 2] = [960, 540];

/// What one sees, and what is told of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Still {
    pub png: Vec<u8>,
    pub size: [usize; 2],
    /// What the numbers name, from 1.
    pub names: Vec<String>,
    /// How many have no number: another one took the place, or there are too many.
    pub unnamed: usize,
    /// What is behind the others, or too small to be seen.
    pub unseen: Vec<String>,
}

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normal(a: V3) -> V3 {
    let long = dot(a, a).sqrt().max(1e-12);
    a.map(|it| it / long)
}

fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn step(low: f32, high: f32, it: f32) -> f32 {
    let t = ((it - low) / (high - low)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A place through a matrix that is told column by column.
fn through(m: &[f32; 16], v: V3) -> [f32; 4] {
    [0, 1, 2, 3].map(|r| m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r])
}

/// Where a corner is in the picture, in points, how deep, and what it is made of there.
#[derive(Clone, Copy)]
struct Corner {
    at: V3,
    /// One over how far it is: what is between two corners is not in the middle of them when one of them is near.
    near: f32,
    place: V3,
    way: V3,
}

/// Each point that is in a face, with the part of each of its corners.
fn points(at: [V3; 3], [wide, high]: [usize; 2], mut each: impl FnMut(usize, V3)) {
    let turn =
        |a: V3, b: V3, x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    let [a, b, c] = at;
    let whole = turn(a, b, c[0], c[1]);
    if whole.abs() < 1e-9 {
        return;
    }
    let ends = |k: usize, most: usize| {
        let all = at.map(|it| it[k]);
        let low = all.into_iter().fold(f32::MAX, f32::min).floor().max(0.0);
        let end = all.into_iter().fold(f32::MIN, f32::max).ceil().max(0.0);
        low as usize..(end as usize).min(most)
    };
    let across = ends(0, wide);
    for y in ends(1, high) {
        for x in across.clone() {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let parts = [
                turn(b, c, px, py) / whole,
                turn(c, a, px, py) / whole,
                turn(a, b, px, py) / whole,
            ];
            if parts.iter().all(|it| *it >= 0.0) {
                each(y * wide + x, parts);
            }
        }
    }
}

/// How far the lamp sees, and what is after that is in the shadow.
struct Shadow<'a> {
    lit: &'a [f32; 16],
    deep: Vec<f32>,
}

impl Shadow<'_> {
    /// From 0 to 1 on each side, and in depth.
    fn at(lit: &[f32; 16], place: V3) -> V3 {
        let [x, y, z, _] = through(lit, place);
        [x, y, z].map(|it| it * 0.5 + 0.5)
    }

    fn put(&mut self, corners: [V3; 3]) {
        let all = SHADOW as f32;
        let at = corners.map(|it| {
            let [x, y, z] = Self::at(self.lit, it);
            [x * all, y * all, z]
        });
        points(at, [SHADOW; 2], |n, parts| {
            let deep = dot(parts, [at[0][2], at[1][2], at[2][2]]);
            self.deep[n] = self.deep[n].min(deep);
        });
    }

    fn sun(&self, place: V3, look: V3, day: f32) -> f32 {
        let lit = self.lit;
        let wide =
            2.0 / (SHADOW as f32 * dot([lit[0], lit[4], lit[8]], [lit[0], lit[4], lit[8]]).sqrt());
        let over = wide * (0.6 + 2.8 * (1.0 - day * day).max(0.0).sqrt());
        let from = [0, 1, 2].map(|k| place[k] + look[k] * over);
        let [x, y, z] = Self::at(lit, from);
        if [x, y, z].iter().any(|it| !(0.0..=1.0).contains(it)) {
            return 1.0;
        }
        let mut all = 0.0;
        for n in -1..=1 {
            for k in -1..=1 {
                let one = |at: f32, by: i32| {
                    let point = at * SHADOW as f32 + by as f32 * 1.3;
                    (point.max(0.0) as usize).min(SHADOW - 1)
                };
                let seen = self.deep[one(y, k) * SHADOW + one(x, n)];
                all += if z - 0.0008 <= seen { 1.0 } else { 0.0 };
            }
        }
        all / 9.0
    }
}

/// What a form is made of: its colour as light, how much one sees of it, how much of a light and of a metal it is.
struct Made {
    color: V3,
    seen: f32,
    glow: f32,
    metal: f32,
}

fn written(it: f32) -> f32 {
    let it = it.clamp(0.0, 1.0);
    match it <= 0.003_130_8 {
        true => it * 12.92,
        false => 1.055 * it.powf(1.0 / 2.4) - 0.055,
    }
}

/// What the screens show there, and how much of it.
fn shaded(picture: &Picture, shadow: &Shadow, it: &Made, place: V3, way: V3) -> (V3, f32) {
    let look = normal(way);
    let (lamp, from) = (picture.lamp, picture.from);
    let edge = (1.0 - dot(look, from).max(0.0)).powi(3);
    if it.seen < 0.99 {
        return (it.color.map(written), (it.seen + 0.5 * edge).min(1.0));
    }
    let up = look[2] * 0.5 + 0.5;
    let low = mix(0.72, 1.0, step(-0.2, 1.6, place[2]));
    let mut day = dot(look, lamp).max(0.0);
    let is_day = day > 0.0;
    if is_day {
        day *= shadow.sun(place, look, day);
    }
    let half = normal([0, 1, 2].map(|k| lamp[k] + from[k]));
    let shine = dot(look, half).max(0.0).powf(mix(26.0, 60.0, it.metal)) * mix(0.12, 0.7, it.metal);
    let shine = if is_day { shine } else { 0.0 };
    let back = dot(look, normal([-lamp[0], 0.5, 0.25])).max(0.0);
    let one = |k: usize| {
        let color = it.color[k];
        let sky = mix([0.10, 0.11, 0.17][k], [0.62, 0.68, 0.86][k], up) * low;
        let mut light = color * (sky + day * [1.62, 1.52, 1.36][k] + back * [0.10, 0.13, 0.26][k]);
        light += shine * mix(1.0, color * 1.6, it.metal);
        light += edge * mix(0.05, 0.16, it.metal) * [0.55, 0.65, 1.0][k];
        light /= 1.0 + 0.22 * light;
        let own = color * if it.glow < 0.0 { 0.92 } else { 1.12 } + 0.02;
        written(mix(light, own, it.glow.abs()))
    };
    ([0, 1, 2].map(one), 1.0)
}

/// Each face of what is there: its corners, and what it is made of.
fn faces(picture: &Picture, mut each: impl FnMut([(V3, V3); 3], &Made)) {
    for group in &picture.groups {
        let (points, faces) = group.shape.mesh();
        for row in group.rows.chunks_exact(ROW) {
            let (x, y, z) = (&row[0..4], &row[4..8], &row[8..12]);
            let wide = [0, 1, 2].map(|k| (x[k] * x[k] + y[k] * y[k] + z[k] * z[k]).max(1e-9));
            let made = Made {
                color: [row[12], row[13], row[14]],
                seen: row[15],
                glow: row[16],
                metal: row[17],
            };
            let corner = |n: u32| {
                let it = &points[n as usize * 6..][..6];
                let at: V3 = [it[0], it[1], it[2]];
                // What is stretched one way looks the other way.
                let look = [0, 1, 2].map(|k| it[3 + k] / wide[k]);
                let turned = |r: &[f32], v: V3| r[0] * v[0] + r[1] * v[1] + r[2] * v[2];
                let place = [x, y, z].map(|r| turned(r, at) + r[3]);
                (place, [x, y, z].map(|r| turned(r, look)))
            };
            for face in faces.chunks_exact(3) {
                each([corner(face[0]), corner(face[1]), corner(face[2])], &made);
            }
        }
    }
}

/// Three numbers for each point, from the left and from the top.
fn drawn(picture: &Picture, [wide, high]: [usize; 2]) -> Vec<u8> {
    let size = [wide * FINE, high * FINE];
    let mut shadow = Shadow {
        lit: &picture.lit,
        deep: vec![1.0; SHADOW * SHADOW],
    };
    faces(picture, |corners, made| {
        if made.seen >= 0.99 {
            shadow.put(corners.map(|it| it.0));
        }
    });
    let back = crate::written(BACK);
    let mut seen: Vec<V3> = vec![back; size[0] * size[1]];
    let mut deep = vec![f32::MAX; size[0] * size[1]];
    // What one sees through comes last, as it was given.
    faces(picture, |corners, made| {
        let corners = corners.map(|(place, way)| {
            let [x, y, z, w] = through(&picture.seen, place);
            let at = [
                (x / w + 1.0) / 2.0 * size[0] as f32,
                (1.0 - y / w) / 2.0 * size[1] as f32,
                z / w,
            ];
            let near = if w > 1e-3 { 1.0 / w } else { f32::NAN };
            Corner {
                at,
                near,
                place,
                way,
            }
        });
        let [a, b, c] = corners.map(|it| it.at);
        // From behind, or behind who looks.
        let turns = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if corners.iter().any(|it| it.near.is_nan()) || turns <= 0.0 {
            return;
        }
        points([a, b, c], size, |n, parts| {
            let far = dot(parts, [a[2], b[2], c[2]]);
            if far >= deep[n] {
                return;
            }
            let near = [0, 1, 2].map(|k| parts[k] * corners[k].near);
            let all = near[0] + near[1] + near[2];
            let of = |what: fn(&Corner) -> V3| {
                let each = corners.each_ref().map(what);
                [0, 1, 2].map(|k| dot(near, [each[0][k], each[1][k], each[2][k]]) / all)
            };
            let (color, much) = shaded(picture, &shadow, made, of(|it| it.place), of(|it| it.way));
            seen[n] = [0, 1, 2].map(|k| mix(seen[n][k], color[k], much));
            if made.seen >= 0.99 {
                deep[n] = far;
            }
        });
    });
    let of = |n: usize| {
        let (x, y) = (n % wide * FINE, n / wide * FINE);
        let fine = (0..FINE * FINE).map(|n| seen[(y + n / FINE) * size[0] + x + n % FINE]);
        let all = fine.fold([0.0; 3], |all: V3, it| [0, 1, 2].map(|k| all[k] + it[k]));
        all.map(|it| (it / (FINE * FINE) as f32 * 255.0).round() as u8)
    };
    (0..wide * high).flat_map(of).collect()
}

/// The ten digits: five rows of three points each.
const DIGITS: [[u8; 5]; 10] = [
    [7, 5, 5, 5, 7],
    [2, 6, 2, 2, 7],
    [7, 1, 7, 4, 7],
    [7, 1, 7, 1, 7],
    [5, 5, 7, 1, 1],
    [7, 4, 7, 1, 7],
    [7, 4, 7, 5, 7],
    [7, 1, 1, 2, 2],
    [7, 5, 7, 5, 7],
    [7, 5, 7, 1, 7],
];

/// A number on its own ground, in the middle of a place of the picture.
fn number(out: &mut [u8], [wide, high]: [usize; 2], at: [f64; 2], n: usize) {
    const BIG: usize = 3;
    const EDGE: usize = 3;
    let digits: Vec<usize> = n
        .to_string()
        .bytes()
        .map(|it| usize::from(it - b'0'))
        .collect();
    let own = [digits.len() * 4 * BIG - BIG + 2 * EDGE, 5 * BIG + 2 * EDGE];
    let from = [(at[0], wide, own[0]), (at[1], high, own[1])].map(|(at, all, own)| {
        let most = all.saturating_sub(own) as f64;
        (at * all as f64 - own as f64 / 2.0).clamp(0.0, most) as usize
    });
    for y in 0..own[1].min(high) {
        for x in 0..own[0].min(wide) {
            let is_ink = || {
                let (x, y) = (x.checked_sub(EDGE)? / BIG, y.checked_sub(EDGE)? / BIG);
                let row = *DIGITS[*digits.get(x / 4)?].get(y)?;
                (x % 4 < 3 && row >> (2 - x % 4) & 1 == 1).then_some(())
            };
            let color = if is_ink().is_some() {
                [255, 255, 255]
            } else {
                [18, 22, 36]
            };
            let place = ((from[1] + y) * wide + from[0] + x) * 3;
            out[place..place + 3].copy_from_slice(&color);
        }
    }
}

fn png(points: &[u8], [wide, high]: [usize; 2]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut file = png::Encoder::new(&mut out, wide as u32, high as u32);
    file.set_color(png::ColorType::Rgb);
    file.set_depth(png::BitDepth::Eight);
    let mut file = file.write_header().map_err(|it| it.to_string())?;
    file.write_image_data(points).map_err(|it| it.to_string())?;
    file.finish().map_err(|it| it.to_string())?;
    Ok(out)
}

/// Seen from where one is first, once all is built, going round it and over it by so much (in radians).
fn look(size: [usize; 2], [around, over]: [f64; 2], only: Option<usize>) -> Look {
    Look {
        is_still: true,
        aspect: size[0] as f64 / size[1] as f64,
        around,
        over,
        only,
        ..Look::default()
    }
}

fn still(
    picture: &Picture,
    size: [usize; 2],
    names: Vec<(String, [f64; 2])>,
) -> Result<Still, String> {
    let mut points = drawn(picture, size);
    for (n, (_, at)) in names.iter().enumerate() {
        number(&mut points, size, *at, n + 1);
    }
    Ok(Still {
        png: png(&points, size)?,
        size,
        names: names.into_iter().map(|it| it.0).collect(),
        unnamed: 0,
        unseen: Vec::new(),
    })
}

pub fn of_structure(it: &Structure, size: [usize; 2], from: [f64; 2]) -> Result<Still, String> {
    let look = look(size, from, it.chosen);
    let names = it.notes(&look, size[0] as f64);
    let names: Vec<_> = names.into_iter().map(|it| (it.text, it.at)).collect();
    let unnamed = it.names().len() - names.len();
    Ok(Still {
        unnamed,
        unseen: it.unseen(&look),
        ..still(&it.at(&look), size, names)?
    })
}

/// One of its moments, the first one being 0.
pub fn of_show(
    it: &Show,
    moment: usize,
    size: [usize; 2],
    from: [f64; 2],
) -> Result<Still, String> {
    let many = it.scenes.len();
    let Some(one): Option<&Scene> = it.scenes.get(moment) else {
        return Err(format!("moment = {moment} (there are {many}, from 0)"));
    };
    let look = look(size, from, None);
    let labels = one.stations.iter().map(|it| it.label.clone());
    let names = labels.zip(one.feet(&look));
    let names = names.filter(|it| !it.0.is_empty()).collect();
    still(&one.at(&look), size, names)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{read, Told};

    const SMALL: [usize; 2] = [320, 180];

    fn points(it: &Still) -> Vec<u8> {
        let file = png::Decoder::new(std::io::Cursor::new(&it.png));
        let mut file = file.read_info().unwrap();
        let mut out = vec![0; file.output_buffer_size().unwrap()];
        file.next_frame(&mut out).unwrap();
        out
    }

    fn seen(source: &str, from: [f64; 2]) -> Still {
        match read(source).unwrap() {
            Told::Structure(it) => of_structure(&it, SMALL, from).unwrap(),
            Told::Show(it) => of_show(&it, 0, SMALL, from).unwrap(),
            other => panic!("{other:?}"),
        }
    }

    /// A tower before a hut that it hides, seen from our side.
    const TOWERS: &str = r#"{"structure":{"as":"city","measures":{"size":"lines","height":"commits"},"things":[
        {"id":"a","label":"tower","size":400,"height":90,"tone":"green"},
        {"id":"b","label":"hut","size":300,"height":2,"tone":"red"}]}}"#;

    #[test]
    fn what_is_there_is_drawn_in_its_colour_and_named_by_a_number() {
        let it = seen(TOWERS, [0.0, 0.0]);
        assert_eq!(it.size, SMALL);
        let points = points(&it);
        assert_eq!(points.len(), 320 * 180 * 3);
        let is = |test: fn(&[u8]) -> bool| points.chunks_exact(3).filter(|it| test(it)).count();
        let green = is(|it| it[1] > 90 && i32::from(it[1]) > i32::from(it[0]) + 40);
        let red = is(|it| it[0] > 90 && i32::from(it[0]) > i32::from(it[1]) + 40);
        assert!(green > 400 && red > 100, "{green} {red}");
        // White is only that of the numbers.
        assert!(is(|it| it == [255, 255, 255]) > 20);
        assert_eq!(it.names.len() + it.unnamed, 2);
        assert!(it.unseen.is_empty(), "{:?}", it.unseen);
        assert_ne!(points, self::points(&seen(TOWERS, [0.6, 0.0])));
    }

    /// From above, one sees the roofs, which are lighter than the walls: not what is inside.
    #[test]
    fn a_roof_hides_what_is_under_it() {
        let block = r#"{"structure":{"as":"city","measures":{"size":"lines"},"things":[{"id":"a","size":9,"tone":"green"}]}}"#;
        let points = points(&seen(block, [0.0, 1.2]));
        let green = points
            .chunks_exact(3)
            .filter(|it| i32::from(it[1]) > i32::from(it[0]) + 40);
        let light: Vec<_> = green.map(|it| it[1]).collect();
        let many = light.iter().filter(|it| **it > 170).count();
        assert!(many * 10 > light.len() * 8, "{many} of {}", light.len());
    }

    #[test]
    fn what_is_behind_the_others_is_said() {
        let huts = (0..60).map(|n| format!(r#"{{"id":"h{n}","label":"h{n}","size":1}}"#));
        let big = (0..12).map(|n| format!(r#"{{"id":"b{n}","size":90000}}"#));
        let all: Vec<_> = huts.chain(big).collect();
        let source = format!(
            r#"{{"structure":{{"as":"city","measures":{{"size":"lines"}},"things":[{}]}}}}"#,
            all.join(",")
        );
        let it = seen(&source, [0.0, 0.0]);
        assert!(it.unnamed > 20, "{}", it.unnamed);
        assert!(
            it.unseen.iter().all(|it| it.starts_with('h')),
            "{:?}",
            it.unseen
        );
    }

    #[test]
    fn machines_are_seen_too_and_a_moment_that_is_not_there_is_refused() {
        let it = seen(crate::tests::TOLD, [0.0, 0.0]);
        assert_eq!(it.names[0], "Plan");
        let Told::Show(show) = read(crate::tests::TOLD).unwrap() else {
            panic!("machines");
        };
        assert!(of_show(&show, 9, SMALL, [0.0, 0.0]).is_err());
    }
}
