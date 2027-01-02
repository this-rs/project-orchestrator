//! A scene without the graphics card: the same forms in the same colours, once, and still.

use po_scene::{BACK, Picture, ROW, written};
use wasm_bindgen::{Clamped, JsCast};
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, ImageData};

type V3 = [f32; 3];

fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// What is drawn so far, point by point, and how far each point is.
struct Sheet {
    size: [usize; 2],
    points: Vec<u8>,
    deep: Vec<f32>,
}

impl Sheet {
    fn new(size: [usize; 2]) -> Self {
        let [r, g, b] = written(BACK).map(|it| (it * 255.0).round() as u8);
        let all = size[0] * size[1];
        Self {
            size,
            points: [r, g, b, 255].repeat(all),
            deep: vec![f32::MAX; all],
        }
    }

    /// Three places, from the left and from the top in points, and how far each is. What one sees through hides nothing.
    fn face(&mut self, at: [V3; 3], color: [f32; 3], seen: f32) {
        let [a, b, c] = at;
        let turn =
            |a: V3, b: V3, x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        let whole = turn(a, b, c[0], c[1]);
        if whole.abs() < 1e-6 {
            return;
        }
        let ends = |n: usize| {
            let all = at.map(|it| it[n]);
            let low = all.into_iter().fold(f32::MAX, f32::min).floor().max(0.0) as usize;
            let high = all.into_iter().fold(f32::MIN, f32::max).ceil().max(0.0) as usize;
            low..high.min(self.size[n])
        };
        let (wide, high) = (ends(0), ends(1));
        for y in high {
            for x in wide.clone() {
                let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                let parts = [
                    turn(b, c, px, py) / whole,
                    turn(c, a, px, py) / whole,
                    turn(a, b, px, py) / whole,
                ];
                if parts.iter().any(|it| *it < 0.0) {
                    continue;
                }
                let deep = dot(parts, [a[2], b[2], c[2]]);
                let n = y * self.size[0] + x;
                if deep >= self.deep[n] {
                    continue;
                }
                for (k, it) in color.into_iter().enumerate() {
                    let point = &mut self.points[n * 4 + k];
                    *point = (f32::from(*point) * (1.0 - seen) + it * 255.0 * seen) as u8;
                }
                if seen >= 1.0 {
                    self.deep[n] = deep;
                }
            }
        }
    }
}

fn sheet(picture: &Picture, size: [usize; 2]) -> Sheet {
    let mut sheet = Sheet::new(size);
    let m = &picture.seen;
    let there = |v: V3| -> V3 {
        let one = |r: usize| m[r] * v[0] + m[4 + r] * v[1] + m[8 + r] * v[2] + m[12 + r];
        let w = one(3);
        [
            (0.5 + one(0) / w / 2.0) * size[0] as f32,
            (0.5 - one(1) / w / 2.0) * size[1] as f32,
            one(2) / w,
        ]
    };
    for group in &picture.groups {
        let (points, faces) = group.shape.mesh();
        for row in group.rows.chunks_exact(ROW) {
            let place = |n: u32| -> V3 {
                let at = &points[n as usize * 6..][..3];
                [0, 1, 2].map(|k| {
                    dot(
                        [row[k * 4], row[k * 4 + 1], row[k * 4 + 2]],
                        [at[0], at[1], at[2]],
                    ) + row[k * 4 + 3]
                })
            };
            for face in faces.chunks_exact(3) {
                let [a, b, c] = [place(face[0]), place(face[1]), place(face[2])];
                let (u, v) = (sub(b, a), sub(c, a));
                let look = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                let long = dot(look, look).sqrt();
                if long < 1e-12 || dot(look, picture.from) <= 0.0 {
                    continue;
                }
                let look = look.map(|it| it / long);
                let day = 0.42 + 0.22 * look[2] + 0.72 * dot(look, picture.lamp).max(0.0);
                let glow = row[16].abs();
                let color = [12, 13, 14].map(|n| {
                    let light = (row[n] * (day * (1.0 - glow) + 1.1 * glow)).clamp(0.0, 1.0);
                    light.powf(1.0 / 2.2)
                });
                sheet.face([there(a), there(b), there(c)], color, row[15]);
            }
        }
    }
    sheet
}

/// Whether it could be drawn.
pub fn draw(canvas: &HtmlCanvasElement, picture: &Picture) -> bool {
    let ink = canvas.get_context("2d").ok().flatten();
    let Some(ink) = ink.and_then(|it| it.dyn_into::<CanvasRenderingContext2d>().ok()) else {
        return false;
    };
    let sheet = sheet(picture, [canvas.width() as usize, canvas.height() as usize]);
    let points = Clamped(&*sheet.points);
    let drawn =
        ImageData::new_with_u8_clamped_array_and_sh(points, canvas.width(), canvas.height());
    drawn.is_ok_and(|it| ink.put_image_data(&it, 0.0, 0.0).is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use po_scene::{Look, Told};

    #[test]
    fn what_is_near_hides_what_is_behind_whatever_comes_first() {
        let near = [[0.0, 0.0, 0.1], [40.0, 0.0, 0.1], [0.0, 40.0, 0.1]];
        let far = near.map(|it| [it[0], it[1], 0.6]);
        for all in [[(near, 1.0), (far, 0.2)], [(far, 0.2), (near, 1.0)]] {
            let mut sheet = Sheet::new([20, 20]);
            all.into_iter()
                .for_each(|(at, color)| sheet.face(at, [color; 3], 1.0));
            assert_eq!(sheet.points[..4], [255; 4]);
        }
        // Seen through, both are there.
        let mut sheet = Sheet::new([20, 20]);
        sheet.face(far, [1.0; 3], 1.0);
        sheet.face(near, [0.0; 3], 0.5);
        assert_eq!(sheet.points[0], 127);
    }

    #[test]
    fn a_scene_is_drawn_and_something_is_left_around_it() {
        let source = r#"{"title":"A","ast":{"kind":"slab","size":[1,1,1]}}"#;
        let Ok(Told::Show(show)) = po_scene::read(source) else {
            panic!("it is a scene");
        };
        let picture = show.scenes[0].at(&Look {
            is_still: true,
            ..Look::default()
        });
        let sheet = sheet(&picture, [120, 60]);
        let there = sheet.deep.iter().filter(|it| **it < 1.0).count();
        assert!((600..6_000).contains(&there), "{there}");
    }
}
