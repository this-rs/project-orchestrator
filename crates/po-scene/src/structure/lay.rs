//! Where each thing goes. What a thing is made of decides it: what holds others is ground under them, what waits for others
//! comes after them, and what is only linked is as near as its links pull it.

use crate::space::{add, long, sub, times, V3};

/// To the right, away, and up: the lowest corner of a thing, and how big it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Room {
    pub at: V3,
    pub size: V3,
}

impl Room {
    pub fn middle(&self) -> V3 {
        [0, 1, 2].map(|n| self.at[n] + self.size[n] / 2.0)
    }

    pub fn top(&self) -> V3 {
        let [x, y, _] = self.middle();
        [x, y, self.at[2] + self.size[2]]
    }
}

/// What is laid out: who is in whom, how much each weighs, how high it is from 0 to 1.
pub(super) struct Asked<'a> {
    pub inside: &'a [Option<usize>],
    pub size: &'a [f64],
    /// None: nobody said it.
    pub high: &'a [Option<f64>],
    pub links: &'a [(usize, usize)],
}

impl Asked<'_> {
    fn many(&self) -> usize {
        self.inside.len()
    }

    pub fn holds(&self, n: usize) -> bool {
        self.inside.contains(&Some(n))
    }

    fn children(&self, of: Option<usize>) -> Vec<usize> {
        (0..self.many()).filter(|n| self.inside[*n] == of).collect()
    }
}

/// How high the ground of what holds others is.
const STEP: f64 = 0.16;
pub(super) const TALLEST: f64 = 4.2;

/// A city: the ground that a thing covers is how big it is, and what holds others is the ground under them.
pub(super) fn city(asked: &Asked) -> Vec<Room> {
    let mut weights = asked.size.to_vec();
    // One that holds others is as big as they are. Those who hold come after who they hold, whatever their order.
    fn weigh(n: usize, asked: &Asked, weights: &mut [f64]) -> f64 {
        let all = asked.children(Some(n));
        if !all.is_empty() {
            weights[n] = all.into_iter().map(|it| weigh(it, asked, weights)).sum();
        }
        weights[n]
    }
    let first = asked.children(None);
    let all: f64 = first.iter().map(|n| weigh(*n, asked, &mut weights)).sum();
    // The smallest one is still a place: one can see it, and touch it.
    let least = all / (asked.many() as f64 * 24.0);
    weights.iter_mut().for_each(|it| *it = it.max(least));

    let mut rooms = vec![
        Room {
            at: [0.0; 3],
            size: [0.0; 3]
        };
        asked.many()
    ];
    let mut to_do = vec![(first, [-6.0, -4.0, 0.0], [12.0, 8.0])];
    while let Some((all, at, size)) = to_do.pop() {
        for (n, [x, y, wide, deep]) in squares(&all, &weights, [at[0], at[1], size[0], size[1]]) {
            let gap = 0.06 * wide.min(deep).min(1.6);
            let (x, y, wide, deep) = (x + gap, y + gap, wide - 2.0 * gap, deep - 2.0 * gap);
            if asked.holds(n) {
                rooms[n] = Room {
                    at: [x, y, at[2]],
                    size: [wide, deep, STEP],
                };
                // Its name is on its edge, on our side.
                let edge = (0.1 * deep).min(0.34);
                let rest = [x + gap, y + edge, at[2] + STEP];
                to_do.push((
                    asked.children(Some(n)),
                    rest,
                    [wide - 2.0 * gap, deep - edge - gap],
                ));
            } else {
                let high = asked.high[n].map_or(0.5, |it| 0.06 + it * TALLEST);
                rooms[n] = Room {
                    at: [x, y, at[2]],
                    size: [wide, deep, high],
                };
            }
        }
    }
    rooms
}

/// A rectangle shared between them, each as near to a square as it can be: the biggest first, row by row.
fn squares(
    all: &[usize],
    weights: &[f64],
    [mut x, y, mut wide, mut deep]: [f64; 4],
) -> Vec<(usize, [f64; 4])> {
    let mut left: Vec<usize> = all.to_vec();
    left.sort_by(|a, b| weights[*b].total_cmp(&weights[*a]).then(a.cmp(b)));
    let whole: f64 = left.iter().map(|n| weights[*n]).sum();
    let unit = wide * deep / whole.max(1e-12);
    let mut out = Vec::with_capacity(left.len());
    let mut from = 0;
    while from < left.len() {
        let side = wide.min(deep);
        // How far from a square the worst one of a row is.
        let worst = |row: &[usize]| {
            let area: f64 = row.iter().map(|n| weights[*n] * unit).sum();
            let thick = area / side;
            let one = |n: &usize| {
                let long = weights[*n] * unit / thick;
                (long / thick).max(thick / long)
            };
            row.iter().map(one).fold(1.0, f64::max)
        };
        let mut to = from + 1;
        while to < left.len() && worst(&left[from..=to]) <= worst(&left[from..to]) {
            to += 1;
        }
        let row = &left[from..to];
        let area: f64 = row.iter().map(|n| weights[*n] * unit).sum();
        let thick = area / side;
        let mut along = 0.0;
        for n in row {
            let long = weights[*n] * unit / thick;
            out.push(match wide >= deep {
                true => (*n, [x, y + deep - along - long, thick, long]),
                false => (*n, [x + along, y + deep - thick, long, thick]),
            });
            along += long;
        }
        match wide >= deep {
            true => (x, wide) = (x + thick, wide - thick),
            false => deep -= thick,
        }
        from = to;
    }
    out
}

/// How big a thing is when it is not a ground: its volume is what it weighs.
fn cubes(asked: &Asked) -> Vec<f64> {
    let most = asked.size.iter().copied().fold(1e-12, f64::max);
    // All of them weigh as much: nothing is said of it, and there is room for the links.
    if asked.size.iter().all(|it| *it == most) {
        return vec![0.9; asked.many()];
    }
    asked
        .size
        .iter()
        .map(|it| 0.35 + 0.95 * (it / most).cbrt())
        .collect()
}

/// Those that wait for nothing on the left, and each one after all those that it comes from. None when some wait for each
/// other.
pub(super) fn ranks(many: usize, links: &[(usize, usize)]) -> Option<Vec<usize>> {
    let mut ranks = vec![0; many];
    for _ in 0..=many {
        let mut is_still = true;
        for (from, to) in links {
            if ranks[*to] <= ranks[*from] {
                ranks[*to] = ranks[*from] + 1;
                is_still = false;
            }
        }
        if is_still {
            return Some(ranks);
        }
    }
    None
}

/// Sheets one after the other: on each, those that are as far from the beginning, near what they come from.
pub(super) fn layers(asked: &Asked, ranks: &[usize]) -> Vec<Room> {
    let sides = cubes(asked);
    let last = ranks.iter().copied().max().unwrap_or(0);
    let apart = if last > 6 { 2.4 } else { 3.4 };
    let mut rooms = vec![
        Room {
            at: [0.0; 3],
            size: [0.0; 3]
        };
        asked.many()
    ];
    let mut places = vec![[0.0_f64; 2]; asked.many()];
    let stacked = |many: usize| match many {
        // One above the other while there are few: none is behind another one.
        few @ 0..=5 => few.max(1),
        many => (many as f64).sqrt().ceil() as usize,
    };
    let own = |rank: usize| (0..asked.many()).filter(move |n| ranks[*n] == rank);
    let rows = (0..=last).map(|it| stacked(own(it).count())).max();
    // As high as a picture lets it be: the names have room between them.
    let wide = last as f64 * apart + 1.0;
    let step = wide / 1.7 / (rows.unwrap_or(1).max(2) - 1) as f64;
    let step = step.clamp(1.8, 3.0);
    for rank in 0..=last {
        let mut own: Vec<usize> = own(rank).collect();
        // Near those that it comes from: the links cross less.
        let pull = |n: usize| {
            let from: Vec<[f64; 2]> = asked
                .links
                .iter()
                .filter(|it| it.1 == n)
                .map(|it| places[it.0])
                .collect();
            let many = from.len().max(1) as f64;
            let sum = from
                .iter()
                .fold([0.0; 2], |a, it| [a[0] + it[0], a[1] + it[1]]);
            [sum[0] / many, sum[1] / many]
        };
        let pulls: Vec<[f64; 2]> = own.iter().map(|n| pull(*n)).collect();
        let mut order: Vec<usize> = (0..own.len()).collect();
        let high = stacked(own.len());
        let across = own.len().div_ceil(high);
        order.sort_by(|a, b| {
            pulls[*b][1]
                .total_cmp(&pulls[*a][1])
                .then(own[*a].cmp(&own[*b]))
        });
        for (row, line) in order.chunks_mut(across).enumerate() {
            line.sort_by(|a, b| {
                pulls[*a][0]
                    .total_cmp(&pulls[*b][0])
                    .then(own[*a].cmp(&own[*b]))
            });
            for (n, it) in line.iter().enumerate() {
                let away = (n as f64 - (line.len() - 1) as f64 / 2.0) * 2.1;
                let up = ((high - 1) as f64 / 2.0 - row as f64) * step;
                places[own[*it]] = [away, up];
            }
        }
        own.sort_unstable();
        for n in own {
            let side = sides[n];
            let [away, up] = places[n];
            let right = (rank as f64 - last as f64 / 2.0) * apart;
            rooms[n] = Room {
                at: [right - side / 4.0, away - side / 2.0, up - side / 2.0],
                size: [side / 2.0, side, side],
            };
        }
    }
    rooms
}

/// What is linked is near, what is not is far, and those of one thing stay together: springs and what pushes, until nothing
/// moves much. The same is always laid out the same way.
pub(super) fn web(asked: &Asked) -> Vec<Room> {
    const TURNS: usize = 300;
    /// How much two of them push each other, and how much all are held together: about 3 apart when nothing links them.
    const PUSH: f64 = 0.5;
    const HOLD: f64 = 0.09;
    let many = asked.many();
    let sides = cubes(asked);
    let wide = 1.8 * (many as f64).cbrt();
    // Spread on a ball, one after the other: never two at the same place.
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut at: Vec<V3> = (0..many)
        .map(|n| {
            let up = 1.0 - 2.0 * (n as f64 + 0.5) / many as f64;
            let (s, c) = (golden * n as f64).sin_cos();
            let flat = (1.0 - up * up).sqrt();
            [wide * flat * c, wide * flat * s, wide * up]
        })
        .collect();
    let holders = asked.inside.iter().enumerate();
    let held = holders.filter_map(|(n, it)| Some((n, (*it)?)));
    let springs: Vec<(usize, usize)> = asked.links.iter().copied().chain(held).collect();
    let mut linked = vec![0.0_f64; many];
    for (a, b) in &springs {
        linked[*a] += 1.0;
        linked[*b] += 1.0;
    }
    for turn in 0..TURNS {
        let mut push = vec![[0.0; 3]; many];
        for a in 0..many {
            for b in a + 1..many {
                let way = sub(at[a], at[b]);
                let far = long(way).max(1e-3);
                let free = (far - (sides[a] + sides[b]) / 2.0).max(0.25);
                let by = times(way, PUSH / (free * free) / far);
                push[a] = add(push[a], by);
                push[b] = sub(push[b], by);
            }
            push[a] = sub(push[a], times(at[a], HOLD));
        }
        for (a, b) in &springs {
            let way = sub(at[*b], at[*a]);
            let far = long(way).max(1e-3);
            // One that is linked to all does not draw all of them onto itself.
            let strong = 0.5 / linked[*a].min(linked[*b]);
            let by = times(way, strong * (far - 1.6) / far);
            push[*a] = add(push[*a], by);
            push[*b] = sub(push[*b], by);
        }
        let most = 0.6 * (1.0 - turn as f64 / TURNS as f64) + 0.01;
        for (it, push) in at.iter_mut().zip(push) {
            let far = long(push).max(1e-9);
            *it = add(*it, times(push, far.min(most) / far));
        }
    }
    // It is seen from its widest side.
    let ends = |n: usize| {
        let all = at.iter().map(|it| it[n]);
        all.fold((f64::MAX, f64::MIN), |(a, b), it| (a.min(it), b.max(it)))
    };
    let wides = [0, 1, 2].map(|n| ends(n).1 - ends(n).0);
    let mut order = [0, 1, 2];
    order.sort_by(|a, b| wides[*b].total_cmp(&wides[*a]));
    let middles = [0, 1, 2].map(|n| (ends(n).0 + ends(n).1) / 2.0);
    let [right, up, away] = order;
    let turned = at
        .iter()
        .map(|it| [right, away, up].map(|n| it[n] - middles[n]));
    let room = |(at, side): (V3, &f64)| Room {
        at: at.map(|it| it - side / 2.0),
        size: [*side; 3],
    };
    turned.zip(&sides).map(room).collect()
}
