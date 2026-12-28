//! The machines of a station: each shows how something works, at rest and when it is its turn.
//!
//! A machine stands on its base, within 1.6 of its middle. `x` goes to the left of who looks, and `-y` comes to them.

use std::f64::consts::{FRAC_PI_4, PI, TAU};

use crate::paint::{matter, plain, Look, Paint};
use crate::space::{between, ease, round_x, round_y, round_z, span, Frame, Solid, STRAIGHT, V3};

pub const NAMES: [&str; 10] = [
    "drawers",
    "dependency-graph",
    "parallel-lanes",
    "knowledge-graph",
    "local-vault",
    "skill-cartridge",
    "stair-procedure",
    "consent-gate",
    "model-selector",
    "reach-devices",
];

/// A light that nobody lit: from the first to the last.
const RESTS: [&str; 5] = ["#585e75", "#7b8094", "#9ea3b2", "#c1c5d1", "#e4e7f0"];
const LINK: &str = "#b9bfd3";

/// When a machine is seen.
#[derive(Debug, Clone, Copy)]
pub struct Moment {
    /// From 0 to 1 for all the stations, and again.
    pub cycle: f64,
    /// It is its turn, how far it is, and how lit.
    pub is_served: bool,
    pub turn: f64,
    pub lit: f64,
    /// Its rank, and the step that the cycle is at.
    pub rank: usize,
    pub step: usize,
    pub tone: &'static str,
}

impl Moment {
    /// Breathes so many times in a cycle, from 0 to 1.
    fn breath(&self, times: f64, shift: f64) -> f64 {
        0.5 + 0.5 * (self.cycle * times * TAU + shift).sin()
    }

    fn again(&self, times: f64, shift: f64) -> f64 {
        (self.cycle * times + shift).rem_euclid(1.0)
    }

    /// Only the station whose turn it is has its colour: what is lit elsewhere is pale.
    fn light(&self, on: f64) -> Look {
        self.light_from(on, 0.25)
    }

    fn light_from(&self, on: f64, least: f64) -> Look {
        let on = least + (1.0 - least) * on.clamp(0.0, 1.0);
        match self.is_served {
            true => plain(self.tone).glows(on),
            false => rest(on),
        }
    }
}

fn rest(on: f64) -> Look {
    plain(RESTS[((on * 4.0).round() as usize).min(4)])
}

fn porcelain() -> Look {
    matter("porcelain")
}

fn graphite() -> Look {
    matter("graphite")
}

pub fn put(name: &str, p: &mut Paint, f: &Frame, m: &Moment) {
    match name {
        "drawers" => drawers(p, f, m),
        "dependency-graph" => dependency_graph(p, f, m),
        "parallel-lanes" => parallel_lanes(p, f, m),
        "knowledge-graph" => knowledge_graph(p, f, m),
        "local-vault" => local_vault(p, f, m),
        "skill-cartridge" => skill_cartridge(p, f, m),
        "stair-procedure" => stair_procedure(p, f, m),
        "consent-gate" => consent_gate(p, f, m),
        "model-selector" => model_selector(p, f, m),
        _ => reach_devices(p, f, m),
    }
}

/// A cabinet whose drawers open one after the other.
fn drawers(p: &mut Paint, f: &Frame, m: &Moment) {
    p.slab(f, [-1.15, -0.75, 0.0], [2.3, 1.6, 2.15], graphite());
    p.slab(f, [-1.2, -0.8, 2.15], [2.4, 1.7, 0.12], matter("steelL"));
    let ajar = (m.again(1.0, 0.0) * 3.0) as usize;
    for k in 0..3 {
        let z = 0.15 + (2 - k) as f64 * 0.66;
        let begins = k as f64 * 0.22;
        let idle = match ajar == k && !m.is_served {
            true => 0.18 * m.breath(6.0, 0.0),
            false => 0.0,
        };
        let open = (0.7 * ease(span(m.turn, begins, begins + 0.4))).max(idle);
        p.slab(
            f,
            [-0.95, -0.72 - open, z + 0.05],
            [1.9, 1.3, 0.46],
            matter("satin"),
        );
        if open > 0.25 {
            for j in 0..2 {
                let x = 0.35 - f64::from(j) * 0.85;
                let high = 0.1 + 0.08 * f64::from(j);
                p.slab(f, [x, -0.6 - open, z + 0.51], [0.5, 0.4, high], porcelain());
            }
        }
        p.slab(f, [-1.05, -0.86 - open, z], [2.1, 0.16, 0.58], porcelain());
        let tag = if open > 0.3 { m.light(1.0) } else { rest(0.4) };
        p.slab(f, [-0.35, -0.9 - open, z + 0.2], [0.7, 0.05, 0.18], tag);
        p.slab(
            f,
            [-0.25, -0.95 - open, z + 0.42],
            [0.5, 0.06, 0.07],
            matter("steelL"),
        );
    }
    p.slab(
        f,
        [-0.8, 0.0, 2.27],
        [1.6, 0.12, 0.7],
        m.light(m.lit.max(0.35)),
    );
}

/// Tasks that are done in the order that they wait for each other, up to the flag.
fn dependency_graph(p: &mut Paint, f: &Frame, m: &Moment) {
    const TASKS: [V3; 4] = [
        [0.7, -0.7, 0.14],
        [-0.7, -0.7, 0.14],
        [0.5, 0.1, 0.14],
        [-0.5, 0.1, 0.14],
    ];
    const GOAL: V3 = [0.0, 0.8, 0.14];
    let links = [
        (TASKS[0], TASKS[2]),
        (TASKS[1], TASKS[2]),
        (TASKS[1], TASKS[3]),
        (TASKS[2], GOAL),
        (TASKS[3], GOAL),
    ];
    p.puck(f, [0.0; 3], 1.5, 0.14, graphite());
    let far = match m.is_served {
        true => 4.0 + m.turn,
        false => m.again(1.0, 0.23) * 5.0,
    };
    let done = far as usize;
    let over = |at: V3| [at[0], at[1], at[2] + 0.3];
    for (a, b) in links {
        p.tube(f, over(a), over(b), 0.08, plain(LINK));
    }
    for (k, at) in TASKS.into_iter().enumerate() {
        let look = if k < done { m.light(1.0) } else { porcelain() };
        p.slab(
            f,
            [at[0] - 0.35, at[1] - 0.28, at[2]],
            [0.7, 0.56, 0.42],
            look,
        );
    }
    let is_there = done >= 5 || m.turn > 0.6;
    let goal = if is_there { m.light(1.0) } else { porcelain() };
    p.puck(f, GOAL, 0.45, 0.4, goal);
    let foot = [GOAL[0], GOAL[1], GOAL[2] + 0.4];
    p.tube(
        f,
        foot,
        [GOAL[0], GOAL[1], GOAL[2] + 2.3],
        0.06,
        matter("steelL"),
    );
    let up = if is_there { 1.0 } else { 0.35 };
    let flag = [GOAL[0] - 0.9, GOAL[1] - 0.03, GOAL[2] + 1.0 + 0.6 * up];
    let look = match (is_there, m.is_served) {
        (true, _) => m.light(1.0),
        (_, true) => plain(m.tone),
        _ => rest(0.3),
    };
    p.slab(f, flag, [0.86, 0.06, 0.55], look);
    let (a, b) = links[done.saturating_sub(1).min(4)];
    p.ball(f, over(between(a, b, far.fract())), 0.14, m.light(1.0));
}

/// Three things that go on together, to three agents.
fn parallel_lanes(p: &mut Paint, f: &Frame, m: &Moment) {
    const LANES: [f64; 3] = [0.8, 0.0, -0.8];
    p.puck(f, [0.0; 3], 1.5, 0.14, graphite());
    let fast = if m.is_served { 2.0 } else { 1.0 };
    for x in LANES {
        p.slab(f, [x - 0.3, 0.55, 0.14], [0.6, 0.45, 0.9], matter("steel"));
        p.slab(
            f,
            [x - 0.24, -0.6, 0.14],
            [0.48, 1.15, 0.06],
            matter("satin"),
        );
        for wave in [0.0, 0.5] {
            let t = m.again(4.0 * fast, wave);
            let y = 0.4 - 0.8 * t;
            let look = if t > 0.85 { m.light(1.0) } else { porcelain() };
            p.slab(f, [x - 0.2, y - 0.2, 0.2], [0.4, 0.4, 0.34], look);
        }
        p.puck(f, [x, -0.9, 0.14], 0.3, 0.5, matter("steelL"));
        p.ball(f, [x, -0.9, 0.86], 0.25, porcelain());
        p.slab(
            f,
            [x - 0.16, -1.17, 0.82],
            [0.32, 0.05, 0.1],
            m.light(m.lit.max(0.6)),
        );
    }
}

/// Notes around a decision; another one comes, and is linked to it.
fn knowledge_graph(p: &mut Paint, f: &Frame, m: &Moment) {
    const NOTES: [V3; 5] = [
        [-0.95, 0.4, 0.9],
        [0.95, 0.5, 1.1],
        [-0.55, -0.85, 0.7],
        [0.75, -0.75, 1.5],
        [0.05, 0.95, 1.7],
    ];
    const DECISION: V3 = [0.0, 0.0, 1.25];
    const COMES: [f64; 2] = [-0.85, -0.5];
    p.puck(f, [0.0; 3], 1.45, 0.14, graphite());
    let near = NOTES.map(|it| (DECISION, it));
    let links: Vec<(V3, V3)> = near
        .into_iter()
        .chain([(NOTES[0], NOTES[4]), (NOTES[1], NOTES[3])])
        .collect();
    for (a, b) in &links {
        p.tube(f, *a, *b, 0.065, plain(LINK));
    }
    for at in NOTES.into_iter().chain([DECISION]) {
        p.tube(
            f,
            [at[0], at[1], 0.14],
            [at[0], at[1], at[2] - 0.2],
            0.03,
            graphite(),
        );
    }
    for at in NOTES {
        p.ball(f, at, 0.3, porcelain());
    }
    let gem = vec![[0.0, -0.42], [0.42, 0.0], [0.0, 0.42]];
    p.put(
        Solid::Turned(gem, 4),
        f.within(DECISION, &STRAIGHT),
        m.light(m.lit.max(0.6)),
    );
    let far = if m.is_served {
        m.turn
    } else {
        m.again(1.0, 0.3)
    };
    let z = 1.55 + 0.5 * (1.0 - ease(span(far, 0.0, 0.5)));
    let [x, y] = COMES;
    p.tube(f, [x, y, 0.14], [x, y, z], 0.03, graphite());
    p.slab(f, [x - 0.28, y - 0.04, z], [0.56, 0.08, 0.4], porcelain());
    let from = [x, y, z + 0.2];
    p.tube(f, from, DECISION, 0.06, matter("steelL"));
    let grows = ease(span(far, 0.5, 0.9));
    if grows > 0.02 {
        p.tube(f, from, between(from, DECISION, grows), 0.08, m.light(1.0));
    }
    let (a, b) = links[(m.again(3.0, 0.0) * links.len() as f64) as usize % links.len()];
    p.ball(f, between(a, b, m.again(21.0, 0.0)), 0.1, m.light(1.0));
}

/// The original stays in a safe; the project has a link to it.
fn local_vault(p: &mut Paint, f: &Frame, m: &Moment) {
    // The safe is open at its front: what is in it is seen when its door turns.
    for (at, size) in [
        ([0.05, 0.6, 0.0], [1.35, 0.1, 1.5]),
        ([0.05, -0.55, 0.0], [0.1, 1.15, 1.5]),
        ([1.3, -0.55, 0.0], [0.1, 1.15, 1.5]),
        ([0.05, -0.55, 0.0], [1.35, 1.2, 0.1]),
        ([0.05, -0.55, 1.4], [1.35, 1.25, 0.1]),
    ] {
        p.slab(f, at, size, graphite());
    }
    for k in 0..3 {
        let z = 0.12 + f64::from(k) * 0.12;
        p.slab(
            f,
            [0.22, -0.4 + f64::from(k) * 0.05, z],
            [1.0, 0.85, 0.07],
            porcelain(),
        );
    }
    let idle = if m.is_served {
        0.0
    } else {
        0.08 * m.breath(2.0, 0.0)
    };
    let open = 1.05 * ease(span(m.turn, 0.05, 0.5)) + idle;
    let door = f.within([1.4, -0.58, 0.05], &round_z(open));
    p.slab(&door, [-1.3, -0.08, 0.0], [1.3, 0.1, 1.4], matter("steel"));
    let dial = door.within([-0.66, -0.12, 0.7], &round_x(PI / 2.0));
    p.put(Solid::Rod(0.2, 0.1), dial, matter("steelL"));
    p.slab(f, [-1.45, -0.6, 0.0], [1.15, 1.25, 0.22], matter("satin"));
    p.slab(f, [-1.35, -0.2, 0.22], [0.95, 0.12, 1.0], porcelain());
    let runs = (m.again(5.0, 0.0) * 5.0) as usize;
    for k in 0..5 {
        let t = (k + 1) as f64 / 6.0;
        let at = [-0.85 + 1.5 * t, -0.25, 1.25 + 0.35 * (t * PI).sin()];
        let on = if k == runs { 0.9 } else { 0.2 };
        p.ball(f, at, 0.09, m.light(m.lit.max(on)));
    }
}

/// The right cartridge goes in the agent when it is needed.
fn skill_cartridge(p: &mut Paint, f: &Frame, m: &Moment) {
    p.slab(f, [-1.3, 0.55, 0.0], [2.6, 0.75, 0.5], graphite());
    let chosen = (m.step + m.rank) % 3;
    let far = if m.is_served {
        ease(span(m.turn, 0.0, 0.7))
    } else {
        0.0
    };
    let is_in = far > 0.95;
    for k in 0..3 {
        let t = if k == chosen { far } else { 0.0 };
        let home = [0.85 - k as f64 * 0.85, 0.92, 0.5];
        let at = between(home, [0.0, -0.05, 1.55], t);
        let idle = match k == chosen && !m.is_served {
            true => 0.12 * m.breath(3.0, 0.0),
            false => 0.0,
        };
        let z = at[2] + (t * PI).sin() * 0.8 + idle;
        p.slab(
            f,
            [at[0] - 0.28, at[1] - 0.16, z],
            [0.56, 0.32, 0.85],
            porcelain(),
        );
        let look = if t > 0.95 { m.light(1.0) } else { rest(0.45) };
        p.slab(
            f,
            [at[0] - 0.2, at[1] - 0.19, z + 0.35],
            [0.4, 0.04, 0.35],
            look,
        );
    }
    p.puck(f, [0.0, -0.55, 0.0], 0.62, 1.0, porcelain());
    p.ball(f, [0.0, -0.55, 1.45], 0.48, porcelain());
    let awake = if is_in {
        1.0
    } else {
        0.3 + 0.2 * m.breath(3.0, 0.0)
    };
    p.slab(f, [-0.34, -1.05, 1.38], [0.68, 0.1, 0.2], m.light(awake));
    p.slab(f, [-0.22, -0.12, 0.95], [0.44, 0.2, 0.3], matter("dark"));
    if is_in {
        p.ball(
            f,
            [0.0, -0.05, 2.6],
            0.13 + 0.05 * m.breath(12.0, 0.0),
            m.light(1.0),
        );
    }
}

/// Steps that a token climbs: each one that is behind it is lit.
fn stair_procedure(p: &mut Paint, f: &Frame, m: &Moment) {
    const WIDE: f64 = 0.59;
    const STEPS: [&str; 4] = ["#6b7290", "#8a90aa", "#b3b9cf", "#dfe3ee"];
    let x = |k: usize| 0.885 - k as f64 * WIDE;
    let top = |k: usize| 0.28 + k as f64 * 0.42;
    let far = if m.is_served {
        3.0 * m.turn
    } else {
        m.again(1.0, 0.0) * 4.0
    };
    let at = far.min(3.0);
    for (k, color) in STEPS.into_iter().enumerate() {
        p.slab(
            f,
            [x(k) - WIDE / 2.0, -0.75, 0.0],
            [WIDE, 1.5, top(k)],
            plain(color),
        );
        let look = if (k as f64) < at {
            m.light(1.0)
        } else {
            matter("dark")
        };
        p.slab(
            f,
            [x(k) - WIDE / 2.0 + 0.06, -0.79, top(k) - 0.18],
            [WIDE - 0.12, 0.05, 0.1],
            look,
        );
    }
    for k in 0..3 {
        let from = [x(k) - 0.12, 0.45, top(k) + 0.035];
        let to = [x(k) - 0.47, 0.45, top(k + 1) + 0.035];
        p.tube(f, from, to, 0.035, matter("steelL"));
    }
    let k = at.min(2.999) as usize;
    let t = at - k as f64;
    let z = top(k) + 0.42 * t + 0.27 + 0.45 * (t * PI).sin();
    p.ball(f, [x(k) - WIDE * t, -0.1, z], 0.27, m.light(1.0));
}

/// Nothing goes from one to the other before somebody says yes.
fn consent_gate(p: &mut Paint, f: &Frame, m: &Moment) {
    for x in [1.05, -1.05] {
        p.slab(f, [x - 0.38, -0.35, 0.0], [0.76, 0.75, 1.55], graphite());
        p.slab(
            f,
            [x - 0.28, -0.39, 0.55],
            [0.56, 0.05, 0.7],
            m.light(m.lit.max(0.45)),
        );
    }
    p.slab(f, [-0.7, -0.35, 0.0], [1.4, 0.5, 0.06], matter("satin"));
    for x in [0.45, -0.45] {
        p.puck(f, [x, -0.65, 0.0], 0.07, 0.9, matter("steelL"));
    }
    let yes = if m.is_served {
        ease(span(m.turn, 0.0, 0.3))
    } else {
        0.0
    };
    let bar = f.within([0.45, -0.65, 0.85], &round_y(1.4 * yes));
    let look = if yes > 0.5 { m.light(1.0) } else { rest(0.7) };
    p.slab(&bar, [-0.95, -0.04, -0.05], [0.95, 0.08, 0.1], look);
    let lamp = if yes > 0.5 { m.light(1.0) } else { rest(0.2) };
    p.ball(f, [0.45, -0.65, 1.05], 0.11, lamp);
    let over = if m.is_served {
        ease(span(m.turn, 0.3, 0.9))
    } else {
        0.0
    };
    let idle = if m.is_served {
        0.0
    } else {
        0.06 * m.breath(6.0, 0.0)
    };
    p.slab(
        f,
        [0.44 - 1.2 * over, -0.32, 0.08 + idle],
        [0.32; 3],
        m.light(1.0),
    );
}

/// One model among four: the hand goes from one to the other, and stays on it when its turn comes.
fn model_selector(p: &mut Paint, f: &Frame, m: &Moment) {
    p.puck(f, [0.0; 3], 1.45, 0.16, graphite());
    let around = |k: usize| FRAC_PI_4 + k as f64 * PI / 2.0;
    let chosen = match m.is_served {
        true => (m.step + m.rank) % 4,
        false => (m.again(2.0, 0.0) * 4.0) as usize % 4,
    };
    for k in 0..4 {
        let (s, c) = around(k).sin_cos();
        let (x, y) = (0.95 * c, 0.95 * s);
        p.slab(
            f,
            [x - 0.36, y - 0.36, 0.16],
            [0.72, 0.72, 0.36],
            matter("dark"),
        );
        let on = if m.is_served { 1.0 } else { 0.7 };
        let look = if k == chosen { m.light(on) } else { rest(0.3) };
        p.slab(f, [x - 0.22, y - 0.22, 0.52], [0.44, 0.44, 0.05], look);
        p.tube(
            f,
            [0.3 * c, 0.3 * s, 0.2],
            [0.7 * c, 0.7 * s, 0.2],
            0.04,
            matter("steelL"),
        );
    }
    p.puck(f, [0.0, 0.0, 0.16], 0.42, 0.5, matter("steelL"));
    let late = match m.is_served {
        true => 1.0 - ease(span(m.turn, 0.0, 0.3)),
        false => 1.0 - ease(span((m.again(2.0, 0.0) * 4.0).fract(), 0.0, 0.4)),
    };
    let hand = f.within([0.0, 0.0, 0.66], &round_z(around(chosen) - PI / 2.0 * late));
    p.slab(&hand, [-0.08, -0.07, 0.0], [0.8, 0.14, 0.1], m.light(1.0));
}

/// A server that a phone and a laptop reach from anywhere.
fn reach_devices(p: &mut Paint, f: &Frame, m: &Moment) {
    p.slab(f, [0.35, 0.2, 0.0], [0.95, 0.9, 1.8], graphite());
    for k in 0..3 {
        let on = 0.5 + 0.5 * m.breath(6.0, f64::from(k));
        p.slab(
            f,
            [0.48, 0.16, 0.4 + f64::from(k) * 0.45],
            [0.7, 0.05, 0.08],
            m.light(on),
        );
    }
    p.ball(f, [0.82, 0.65, 2.22], 0.42, porcelain());
    p.slab(f, [-1.35, -1.0, 0.0], [0.6, 0.14, 1.1], matter("dark"));
    let screen = m.light_from(m.lit.max(m.breath(3.0, 0.0)), 0.55);
    p.slab(f, [-1.29, -1.03, 0.08], [0.48, 0.04, 0.92], screen);
    p.slab(f, [-0.6, -0.95, 0.0], [1.1, 0.75, 0.08], matter("steelL"));
    let lid = f.within([-0.05, -0.25, 0.08], &round_x(-0.25));
    let screen = m.light_from(m.lit.max(m.breath(3.0, 1.0)), 0.55);
    p.slab(&lid, [-0.525, -0.03, 0.0], [1.05, 0.06, 0.7], screen);
    for k in 0..6 {
        let to = [[-1.05, -1.0, 1.25], [-0.05, -0.4, 0.85]][k % 2];
        let t = m.again(if m.is_served { 3.0 } else { 1.0 }, k as f64 / 3.0);
        let at = between([0.6, 0.0, 1.6], to, t);
        p.ball(
            f,
            [at[0], at[1], at[2] + 0.5 * (t * PI).sin()],
            0.08,
            m.light(1.0),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moment(cycle: f64, turn: Option<f64>) -> Moment {
        Moment {
            cycle,
            is_served: turn.is_some(),
            turn: turn.unwrap_or(0.0),
            lit: if turn.is_some() { 1.0 } else { 0.0 },
            rank: 1,
            step: 3,
            tone: "#38bdf8",
        }
    }

    fn pieces(name: &str, m: &Moment) -> Vec<crate::paint::Piece> {
        let mut paint = Paint::new();
        put(name, &mut paint, &Frame::HERE, m);
        paint.pieces
    }

    #[test]
    fn each_stands_on_its_base_and_stays_over_it() {
        for name in NAMES {
            for n in 0..20 {
                let t = f64::from(n) / 20.0;
                for m in [moment(t, None), moment(t, Some(t))] {
                    let all = pieces(name, &m);
                    assert!((8..60).contains(&all.len()), "{name}: {}", all.len());
                    for it in &all {
                        let [x, y, z] = it.frame.at;
                        // A drawer comes out, and nothing else.
                        let far = if name == "drawers" { 2.2 } else { 1.85 };
                        assert!(
                            x.hypot(y) < far && (0.0..3.2).contains(&z),
                            "{name} {x} {y} {z}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn it_ends_its_cycle_where_it_began() {
        for name in NAMES {
            let (a, b) = (
                pieces(name, &moment(0.0, None)),
                pieces(name, &moment(1.0, None)),
            );
            assert_eq!(a.len(), b.len(), "{name}");
            let far = |a: V3, b: V3| crate::space::long(crate::space::sub(a, b));
            assert!(
                a.iter()
                    .zip(&b)
                    .all(|(a, b)| far(a.frame.at, b.frame.at) < 1e-6),
                "{name}"
            );
        }
    }

    #[test]
    fn a_colour_says_whose_turn_it_is() {
        for name in NAMES {
            let has = |m: Moment| pieces(name, &m).iter().any(|it| it.look.color == m.tone);
            assert!(
                has(moment(0.4, Some(0.9))) && !has(moment(0.4, None)),
                "{name}"
            );
        }
    }
}
