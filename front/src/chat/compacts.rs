//! What was said gets too long, and is made shorter: it falls into a point, for as long as that lasts. All of it follows
//! from the time: a picture is the same each time that it is asked for the same moment.

use std::cell::{Cell, RefCell};
use std::f64::consts::TAU;
use std::rc::Rc;

use leptos::html;
use leptos::prelude::*;
use wasm_bindgen::prelude::*;
use web_sys::{CanvasGradient, CanvasRenderingContext2d};

use crate::tr;

/// How high it is, in pixels.
const HIGH: f64 = 96.0;
const MANY: usize = 150;
/// How long one of them takes to fall.
const FALLS_MS: f64 = 3_400.0;
/// How far back its trail goes.
const TRAIL_MS: f64 = 90.0;
/// The moment that is shown to whoever wants nothing to move.
const STILL_MS: f64 = 1_500.0;

type Colour = (f64, f64, f64);
const COLD: Colour = (99.0, 102.0, 241.0);
const WARM: Colour = (56.0, 189.0, 248.0);
const HOT: Colour = (236.0, 254.0, 255.0);

/// One of them: where it begins, and how it falls.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Grain {
    far: f64,
    angle: f64,
    spin: f64,
    speed: f64,
    begins: f64,
    over: f64,
    size: f64,
}

#[derive(Debug, Clone, Copy)]
struct Pose {
    x: f64,
    y: f64,
    radius: f64,
    alpha: f64,
    /// From 0, far and cold, to 1, about to be gone.
    heat: f64,
    is_near: bool,
}

/// The same numbers each time.
struct Dice(u32);

impl Dice {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut it = (self.0 ^ (self.0 >> 15)).wrapping_mul(self.0 | 1);
        it ^= it.wrapping_add((it ^ (it >> 7)).wrapping_mul(it | 61));
        f64::from(it ^ (it >> 14)) / 4_294_967_296.0
    }
}

fn grains() -> Vec<Grain> {
    let mut dice = Dice(1);
    let one = |_| Grain {
        // There are more of them at the edge than near the middle.
        far: 0.3 + 0.7 * dice.next().sqrt(),
        angle: dice.next() * TAU,
        spin: 0.85 + dice.next() * 0.3,
        speed: 0.8 + dice.next() * 0.45,
        begins: dice.next(),
        over: dice.next() * 2.0 - 1.0,
        size: 0.7 + dice.next() * 1.5,
    };
    (0..MANY).map(one).collect()
}

/// The middle of the disc, and its two half widths: one looks at it from the side.
fn disc(wide: f64) -> (f64, f64, f64, f64) {
    (wide / 2.0, HIGH / 2.0, wide * 0.46, HIGH * 0.3)
}

impl Grain {
    fn at(&self, ms: f64, wide: f64) -> Pose {
        let phase = (ms / (FALLS_MS * self.speed) + self.begins).rem_euclid(1.0);
        // Slowly at first, then faster and faster.
        let fallen = phase.powf(2.4);
        let r = self.far * (1.0 - fallen) + 0.015;
        let angle = self.angle + self.spin * (phase * 1.5 + 5.0 * fallen) * TAU * 0.5;
        let (cx, cy, a, b) = disc(wide);
        let (sin, cos) = angle.sin_cos();
        let comes = (phase / 0.1).clamp(0.0, 1.0);
        let goes = 1.0 - ((phase - 0.9) / 0.1).clamp(0.0, 1.0);
        Pose {
            x: cx + r * a * cos,
            y: cy + r * b * sin + self.over * HIGH * 0.1 * (1.0 - fallen) * r,
            radius: self.size * (0.8 + 0.3 * sin) * (1.0 - 0.55 * fallen),
            alpha: comes * goes * (0.55 + 0.45 * fallen) * (0.85 + 0.15 * sin),
            heat: fallen,
            is_near: sin > 0.0,
        }
    }
}

/// The middle beats: slowly, and a little faster over it.
fn beat(ms: f64) -> f64 {
    let t = ms / FALLS_MS;
    0.6 + 0.3 * (t * TAU).sin() + 0.1 * (t * TAU * 4.5).sin()
}

fn colour(heat: f64) -> Colour {
    let heat = heat.clamp(0.0, 1.0);
    let (from, to, t) = match heat < 0.6 {
        true => (COLD, WARM, heat / 0.6),
        false => (WARM, HOT, (heat - 0.6) / 0.4),
    };
    let between = |a: f64, b: f64| (a + (b - a) * t).round();
    (
        between(from.0, to.0),
        between(from.1, to.1),
        between(from.2, to.2),
    )
}

fn rgba((r, g, b): Colour, alpha: f64) -> String {
    format!("rgba({r}, {g}, {b}, {alpha:.3})")
}

fn shades(it: &CanvasGradient, stops: &[(f32, String)]) {
    for (at, colour) in stops {
        let _ = it.add_color_stop(*at, colour);
    }
}

fn falls(on: &CanvasRenderingContext2d, all: &[Grain], wide: f64, ms: f64, near: bool) {
    on.set_line_cap("round");
    for it in all {
        let now = it.at(ms, wide);
        if now.alpha <= 0.02 || now.is_near != near {
            continue;
        }
        let before = it.at(ms - TRAIL_MS, wide);
        let hue = colour(now.heat);
        // One that starts again has no trail from where it ended.
        if (now.x - before.x).hypot(now.y - before.y) < wide * 0.25 {
            let trail = on.create_linear_gradient(before.x, before.y, now.x, now.y);
            shades(
                &trail,
                &[(0.0, rgba(hue, 0.0)), (1.0, rgba(hue, now.alpha * 0.9))],
            );
            on.set_stroke_style_canvas_gradient(&trail);
            on.set_line_width((now.radius * 1.1).max(0.6));
            on.begin_path();
            on.move_to(before.x, before.y);
            on.line_to(now.x, now.y);
            on.stroke();
        }
        on.set_fill_style_str(&rgba(hue, now.alpha.min(1.0)));
        on.begin_path();
        let _ = on.arc(now.x, now.y, now.radius.max(0.1), 0.0, TAU);
        on.fill();
    }
}

/// The point where all of it goes: what shines around it, a ring that turns, and its middle.
fn middle(on: &CanvasRenderingContext2d, wide: f64, ms: f64) {
    const RING: f64 = 0.075;
    let (cx, cy, a, b) = disc(wide);
    let beat = beat(ms);
    if let Ok(around) = on.create_radial_gradient(cx, cy, 0.0, cx, cy, a * 0.5) {
        shades(
            &around,
            &[
                (0.0, rgba((125.0, 140.0, 255.0), 0.16 + 0.1 * beat)),
                (0.4, rgba(COLD, 0.06)),
                (1.0, rgba(COLD, 0.0)),
            ],
        );
        on.set_fill_style_canvas_gradient(&around);
        on.fill_rect(0.0, 0.0, wide, HIGH);
    }
    let turn = (ms / 1_400.0) % TAU;
    let arcs = [
        (1.0, (165.0, 180.0, 252.0), 0.18 + 0.12 * beat, 0.0, TAU),
        (1.6, HOT, 0.55 + 0.3 * beat, turn, turn + 0.9),
    ];
    for (line, hue, alpha, from, to) in arcs {
        on.set_line_width(line);
        on.set_stroke_style_str(&rgba(hue, alpha));
        on.begin_path();
        let _ = on.ellipse(cx, cy, a * RING, b * RING * 1.9, 0.0, from, to);
        on.stroke();
    }
    if let Ok(core) = on.create_radial_gradient(cx, cy, 0.0, cx, cy, 11.0 + 3.0 * beat) {
        shades(
            &core,
            &[
                (0.0, rgba((255.0, 255.0, 255.0), 0.9 * beat + 0.1)),
                (0.35, rgba((186.0, 230.0, 253.0), 0.5 * beat)),
                (1.0, rgba(WARM, 0.0)),
            ],
        );
        on.set_fill_style_canvas_gradient(&core);
        on.begin_path();
        let _ = on.arc(cx, cy, 14.0, 0.0, TAU);
        on.fill();
    }
}

fn draws(on: &CanvasRenderingContext2d, all: &[Grain], wide: f64, ms: f64) {
    let _ = on.set_global_composite_operation("source-over");
    on.clear_rect(0.0, 0.0, wide, HIGH);
    let _ = on.set_global_composite_operation("lighter");
    // Half of them pass behind the middle.
    falls(on, all, wide, ms, false);
    middle(on, wide, ms);
    falls(on, all, wide, ms, true);
}

/// What draws the next one, for as long as it is on the page.
#[derive(Default)]
struct Next {
    draws: RefCell<Option<Closure<dyn FnMut(f64)>>>,
    asked: Cell<i32>,
}

impl Next {
    fn asks(&self) {
        if let Some(draws) = &*self.draws.borrow() {
            let asked = window().request_animation_frame(draws.as_ref().unchecked_ref());
            self.asked.set(asked.unwrap_or_default());
        }
    }
}

impl Drop for Next {
    fn drop(&mut self) {
        let _ = window().cancel_animation_frame(self.asked.get());
    }
}

#[component]
pub fn Compacts() -> impl IntoView {
    let canvas = NodeRef::<html::Canvas>::new();
    let next = StoredValue::new_local(None::<Rc<Next>>);
    Effect::new(move |_| {
        let Some(canvas) = canvas.get() else { return };
        let on = canvas.get_context("2d").ok().flatten();
        let Some(on) = on.and_then(|it| it.dyn_into::<CanvasRenderingContext2d>().ok()) else {
            return;
        };
        let still = window()
            .match_media("(prefers-reduced-motion: reduce)")
            .ok()
            .flatten()
            .is_some_and(|it| it.matches());
        let all = grains();
        let mut began = None;
        let mut was = 0.0;
        let frame = Rc::<Next>::default();
        let then = Rc::downgrade(&frame);
        frame.draws.replace(Some(Closure::new(move |now: f64| {
            // It is gone.
            let Some(then) = then.upgrade() else { return };
            let wide = f64::from(canvas.client_width());
            let points = window().device_pixel_ratio();
            if wide != was {
                was = wide;
                canvas.set_width((wide * points).round().max(1.0) as u32);
                canvas.set_height((HIGH * points).round() as u32);
                let _ = on.set_transform(points, 0.0, 0.0, points, 0.0, 0.0);
            }
            let ms = match still {
                true => STILL_MS,
                false => now - *began.get_or_insert(now),
            };
            draws(&on, &all, wide, ms);
            // A page that nobody looks at is not asked for its next picture: the browser waits by itself.
            if !still {
                then.asks();
            }
        })));
        frame.asks();
        next.set_value(Some(frame));
    });
    view! {
        <div class="po-compacts" role="status">
            <canvas node_ref=canvas aria-hidden="true"></canvas>
            <span>{tr!("chatA-messages.compaction.label")}</span>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_of_them_fall_to_the_middle_and_none_leaves_the_place() {
        let all = grains();
        assert_eq!(all.len(), MANY);
        // The same each time.
        assert_eq!(all, grains());
        let (cx, _, a, _) = disc(600.0);
        for it in &all {
            assert!((0.3..=1.0).contains(&it.far) && (0.0..1.0).contains(&it.begins));
            let begins = -it.begins * FALLS_MS * it.speed;
            let ends = begins + 0.999 * FALLS_MS * it.speed;
            assert!((it.at(ends, 600.0).x - cx).abs() < a * 0.03);
            for step in 0..50 {
                let now = it.at(f64::from(step) * 100.0, 600.0);
                assert!((0.0..=600.0).contains(&now.x) && (0.0..=HIGH).contains(&now.y));
                assert!((0.0..=1.0).contains(&now.alpha) && now.radius > 0.0);
            }
        }
        assert_eq!((colour(0.0), colour(0.6), colour(2.0)), (COLD, WARM, HOT));
    }
}
