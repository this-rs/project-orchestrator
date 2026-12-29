//! Where each component goes in the drawing: what needs others is on their left, and the lines cross as little as one can.
//!
//! In columns, as Sugiyama does: a component is after all those that need it, a line that goes over a column has its place
//! there, each column is put in the order that crosses the fewest lines, then each one goes in front of what it is tied to.

use std::collections::HashSet;

pub const WIDE: f64 = 176.0;
pub const HIGH: f64 = 58.0;
/// Between two columns: the lines turn there, and say what goes through them.
const APART: f64 = 92.0;
/// Between two of a column.
const GAP: f64 = 22.0;
/// The room of a line that goes over a column.
const PASSES: f64 = 14.0;
/// How many times the columns are put in order, one way then the other.
const SWEEPS: usize = 12;

/// Where they are, from the top left corner.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Laid {
    pub at: Vec<[f64; 2]>,
    /// The points of each link, two by two: a line goes straight in a column, and turns between two.
    pub lines: Vec<Vec<[f64; 2]>>,
    pub size: [f64; 2],
}

/// Something in a column: a component, or a line that goes over it.
#[derive(Debug, Clone, Copy)]
struct Item {
    column: usize,
    high: f64,
}

/// The links that go on forward once those that close a circle are turned round.
fn forward(n: usize, links: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut leads = vec![Vec::new(); n];
    for &(from, to) in links {
        leads[from].push(to);
    }
    // 0: not seen; 1: one is after it; 2: all that is after it was seen.
    let (mut seen, mut back) = (vec![0u8; n], HashSet::new());
    for first in 0..n {
        let mut path = vec![(first, 0)];
        if seen[first] != 0 {
            continue;
        }
        seen[first] = 1;
        while let Some((at, next)) = path.pop() {
            let Some(&to) = leads[at].get(next) else {
                seen[at] = 2;
                continue;
            };
            path.push((at, next + 1));
            match seen[to] {
                0 => {
                    seen[to] = 1;
                    path.push((to, 0));
                }
                1 => {
                    back.insert((at, to));
                }
                _ => {}
            }
        }
    }
    let turned = |&(from, to): &(usize, usize)| match back.contains(&(from, to)) {
        true => (to, from),
        false => (from, to),
    };
    links.iter().map(turned).collect()
}

/// The column of each: after all that lead to it. One that nothing leads to is beside what it leads to, unless it is one of
/// those by which one comes in.
fn columns(n: usize, links: &[(usize, usize)], comes_in: &[bool]) -> Vec<usize> {
    let (mut column, mut awaits) = (vec![0; n], vec![0; n]);
    for &(_, to) in links {
        awaits[to] += 1;
    }
    let nothing_before: Vec<bool> = awaits.iter().map(|it| *it == 0).collect();
    let mut ready: Vec<usize> = (0..n).filter(|it| awaits[*it] == 0).collect();
    while let Some(at) = ready.pop() {
        for &(_, to) in links.iter().filter(|it| it.0 == at) {
            column[to] = column[to].max(column[at] + 1);
            awaits[to] -= 1;
            if awaits[to] == 0 {
                ready.push(to);
            }
        }
    }
    for at in (0..n).filter(|it| nothing_before[*it] && !comes_in[*it]) {
        let after = links.iter().filter(|it| it.0 == at).map(|it| column[it.1]);
        if let Some(nearest) = after.min() {
            column[at] = nearest - 1;
        }
    }
    column
}

/// How many lines cross between two columns, each said by the places of its two ends.
fn crossed(mut ends: Vec<(usize, usize)>) -> usize {
    ends.sort_unstable();
    let pairs = ends.iter().enumerate();
    pairs
        .map(|(n, a)| ends[n + 1..].iter().filter(|b| b.1 < a.1).count())
        .sum()
}

/// Each as near as can be to where it would go, in this order and without touching: what is pushed is pushed as little as
/// one can (the regression that keeps an order, by putting together those that are too close).
fn settled(wanted: &[f64], high: &[f64]) -> Vec<f64> {
    let mut before = Vec::with_capacity(high.len());
    let mut sum = 0.0;
    for it in high {
        before.push(sum);
        sum += it + GAP;
    }
    // The mean of each group, and how many are in it.
    let mut groups: Vec<(f64, usize)> = Vec::new();
    for (wanted, before) in wanted.iter().zip(&before) {
        let mut group = (wanted - before, 1);
        while let Some(last) = groups.pop_if(|last| last.0 > group.0) {
            let n = last.1 + group.1;
            let mean = (last.0 * last.1 as f64 + group.0 * group.1 as f64) / n as f64;
            group = (mean, n);
        }
        groups.push(group);
    }
    let each = groups
        .into_iter()
        .flat_map(|(mean, n)| std::iter::repeat_n(mean, n));
    each.zip(before).map(|(at, before)| at + before).collect()
}

/// Puts `n` of them, tied by these links, each once. `comes_in` says by which ones one comes in.
pub fn laid(n: usize, links: &[(usize, usize)], comes_in: &[bool]) -> Laid {
    let mut tied = vec![false; n];
    for &(from, to) in links.iter().filter(|it| it.0 != it.1) {
        (tied[from], tied[to]) = (true, true);
    }
    let own: Vec<(usize, usize)> = links.iter().copied().filter(|it| it.0 != it.1).collect();
    let ahead = forward(n, &own);
    let column = columns(n, &ahead, comes_in);

    let mut items: Vec<Item> = column
        .iter()
        .map(|&column| Item { column, high: HIGH })
        .collect();
    // What each line goes through, from its first end to the last one.
    let mut chains = Vec::with_capacity(ahead.len());
    for &(from, to) in &ahead {
        let mut chain = vec![from];
        for column in column[from] + 1..column[to] {
            chain.push(items.len());
            items.push(Item {
                column,
                high: PASSES,
            });
        }
        chain.push(to);
        chains.push(chain);
    }
    let steps: Vec<(usize, usize)> = chains
        .iter()
        .flat_map(|chain| chain.windows(2).map(|two| (two[0], two[1])))
        .collect();
    let deep = (0..n).filter(|it| tied[*it]).map(|it| column[it] + 1).max();
    let mut order: Vec<Vec<usize>> = vec![Vec::new(); deep.unwrap_or_default()];
    for (it, item) in items.iter().enumerate() {
        if it >= n || tied[it] {
            order[item.column].push(it);
        }
    }

    let places = |order: &[Vec<usize>]| {
        let mut place = vec![0; items.len()];
        for column in order {
            for (n, it) in column.iter().enumerate() {
                place[*it] = n;
            }
        }
        place
    };
    let crossings = |order: &[Vec<usize>]| -> usize {
        let place = places(order);
        let between = |column: usize| {
            let here = steps.iter().filter(|it| items[it.0].column == column);
            crossed(here.map(|it| (place[it.0], place[it.1])).collect())
        };
        (0..order.len()).map(between).sum()
    };
    let mean = |of: usize, before: bool, value: &[f64]| {
        let near = steps.iter().filter_map(|&(from, to)| match before {
            true => (to == of).then_some(from),
            false => (from == of).then_some(to),
        });
        let (sum, n) = near.fold((0.0, 0), |(sum, n), it| (sum + value[it], n + 1));
        (n > 0).then(|| sum / f64::from(n))
    };
    let mut best = (crossings(&order), order.clone());
    for sweep in 0..SWEEPS {
        let before = sweep % 2 == 0;
        let deep = order.len();
        for step in 1..deep {
            let at = if before { step } else { deep - 1 - step };
            let place: Vec<f64> = places(&order).into_iter().map(|it| it as f64).collect();
            order[at].sort_by(|a, b| {
                let to = |it: &usize| mean(*it, before, &place).unwrap_or(place[*it]);
                to(a).total_cmp(&to(b))
            });
        }
        let now = crossings(&order);
        if now < best.0 {
            best = (now, order.clone());
        }
    }
    let order = best.1;

    // The middle of each, on the way down.
    let mut middle = vec![0.0; items.len()];
    for column in &order {
        let mut top = 0.0;
        for it in column {
            middle[*it] = top + items[*it].high / 2.0;
            top += items[*it].high + GAP;
        }
    }
    for sweep in 0..SWEEPS {
        let before = sweep % 2 == 0;
        let deep = order.len();
        for step in 0..deep {
            let column = &order[if before { step } else { deep - 1 - step }];
            let high: Vec<f64> = column.iter().map(|it| items[*it].high).collect();
            let wanted: Vec<f64> = column
                .iter()
                .map(|it| {
                    // At the end, in front of all that it is tied to.
                    let sides = [mean(*it, before, &middle), mean(*it, !before, &middle)];
                    let near = match sweep + 2 < SWEEPS {
                        true => sides[0].or(sides[1]),
                        false => match sides {
                            [Some(a), Some(b)] => Some((a + b) / 2.0),
                            [a, b] => a.or(b),
                        },
                    };
                    near.unwrap_or(middle[*it]) - items[*it].high / 2.0
                })
                .collect();
            for (it, top) in column.iter().zip(settled(&wanted, &high)) {
                middle[*it] = top + items[*it].high / 2.0;
            }
        }
    }
    let drawn = || order.iter().flatten().copied();
    let top = drawn()
        .map(|it| middle[it] - items[it].high / 2.0)
        .fold(f64::INFINITY, f64::min);
    let under = drawn()
        .map(|it| middle[it] + items[it].high / 2.0 - top)
        .fold(0.0, f64::max);
    let left = |column: usize| column as f64 * (WIDE + APART);
    let mut at = vec![[0.0; 2]; n];
    for it in drawn().filter(|it| *it < n) {
        at[it] = [left(items[it].column), middle[it] - HIGH / 2.0 - top];
    }

    // Those that nothing ties are apart, under the others, as wide as them.
    let mut wide = order.len() as f64 * (WIDE + APART) - APART;
    let alone: Vec<usize> = (0..n).filter(|it| !tied[*it]).collect();
    let across = (((wide + GAP) / (WIDE + GAP)).floor() as usize).max(4);
    let from = if order.is_empty() {
        0.0
    } else {
        under + 2.0 * GAP
    };
    let mut high = under;
    for (n, it) in alone.iter().enumerate() {
        let (x, y) = ((n % across) as f64, (n / across) as f64);
        at[*it] = [x * (WIDE + GAP), from + y * (HIGH + GAP)];
        wide = wide.max(at[*it][0] + WIDE);
        high = high.max(at[*it][1] + HIGH);
    }

    // The lines that leave a side of a component, or that come there, are one above the other.
    let ports = |right: bool| {
        let mut port = vec![0.0; steps.len()];
        for it in 0..n {
            let end = |step: &(usize, usize)| {
                if right {
                    (step.0, step.1)
                } else {
                    (step.1, step.0)
                }
            };
            let here = steps.iter().enumerate();
            let mut here: Vec<(usize, usize)> = here
                .filter(|(_, step)| end(step).0 == it)
                .map(|(n, step)| (n, end(step).1))
                .collect();
            here.sort_by(|a, b| middle[a.1].total_cmp(&middle[b.1]));
            let apart = ((HIGH - 16.0) / here.len().max(1) as f64).min(12.0);
            let first = -apart * (here.len().saturating_sub(1)) as f64 / 2.0;
            for (place, (step, _)) in here.into_iter().enumerate() {
                port[step] = first + apart * place as f64;
            }
        }
        port
    };
    let (leaves, comes) = (ports(true), ports(false));
    let mut step = 0;
    let mut drawn = Vec::with_capacity(chains.len());
    for (chain, was) in chains.iter().zip(&own) {
        let mut line = Vec::with_capacity(2 * chain.len());
        for two in chain.windows(2) {
            let (from, to) = (items[two[0]], items[two[1]]);
            line.push([
                left(from.column) + WIDE,
                middle[two[0]] - top + leaves[step],
            ]);
            line.push([left(to.column), middle[two[1]] - top + comes[step]]);
            step += 1;
        }
        if chain[0] != was.0 {
            line.reverse();
        }
        drawn.push(line);
    }
    let mut drawn = drawn.into_iter();
    let line = |&(from, to): &(usize, usize)| match from == to {
        true => Vec::new(),
        false => drawn.next().unwrap_or_default(),
    };
    Laid {
        lines: links.iter().map(line).collect(),
        at,
        size: [wide.max(0.0), high],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apart(laid: &Laid) -> bool {
        let at = &laid.at;
        let pairs = at.iter().enumerate();
        pairs.into_iter().all(|(n, a)| {
            at[n + 1..]
                .iter()
                .all(|b| (a[0] - b[0]).abs() >= WIDE - 0.01 || (a[1] - b[1]).abs() >= HIGH - 0.01)
        })
    }

    #[test]
    fn what_needs_others_is_on_their_left() {
        // A page, a server, two stores, and a command that goes to a store.
        let links = [(0, 1), (1, 2), (1, 3), (4, 3)];
        let laid = laid(5, &links, &[true, false, false, false, false]);
        for (from, to) in links {
            assert!(laid.at[from][0] < laid.at[to][0], "{from} -> {to}");
        }
        assert!(apart(&laid), "{:?}", laid.at);
        // The command is beside what it needs, and not where one comes in.
        assert_eq!(laid.at[4][0], laid.at[1][0]);
        let inside =
            |[x, y]: [f64; 2]| x >= 0.0 && y >= 0.0 && x <= laid.size[0] && y <= laid.size[1];
        assert!(laid.lines.iter().flatten().all(|it| inside(*it)));
        assert!(
            laid.at
                .iter()
                .all(|it| inside([it[0] + WIDE, it[1] + HIGH]))
        );
    }

    #[test]
    fn a_line_leaves_one_and_comes_to_the_other() {
        // A circle, and a link that goes over a column.
        let links = [(0, 1), (1, 2), (2, 0), (0, 2), (1, 1)];
        let laid = laid(3, &links, &[false; 3]);
        assert!(apart(&laid));
        assert!(laid.lines[4].is_empty(), "nothing leads to itself");
        for ((from, to), line) in links.iter().zip(&laid.lines).take(4) {
            let on = |at: [f64; 2], point: [f64; 2]| {
                let down = point[1] - at[1];
                (point[0] == at[0] || point[0] == at[0] + WIDE) && (0.0..=HIGH).contains(&down)
            };
            assert!(on(laid.at[*from], line[0]), "{from} -> {to}: {line:?}");
            assert!(on(laid.at[*to], line[line.len() - 1]), "{from} -> {to}");
            assert!(line.len().is_multiple_of(2));
        }
    }

    #[test]
    fn lines_do_not_cross_when_they_need_not() {
        let links = [(0, 5), (1, 4), (2, 3)];
        let laid = laid(6, &links, &[false; 6]);
        let mut ends: Vec<_> = links.map(|(a, b)| (laid.at[a][1], laid.at[b][1])).into();
        ends.sort_by(|a, b| a.0.total_cmp(&b.0));
        assert!(ends.windows(2).all(|two| two[0].1 < two[1].1), "{ends:?}");
        // Each in front of the one that it needs.
        assert!(ends.iter().all(|(a, b)| (a - b).abs() < 0.01), "{ends:?}");
    }

    #[test]
    fn those_that_nothing_ties_are_apart() {
        assert_eq!(laid(0, &[], &[]), Laid::default());
        let laid = laid(9, &[(0, 1)], &[false; 9]);
        assert!(apart(&laid));
        let under = laid.at[0][1].max(laid.at[1][1]) + HIGH;
        assert!(laid.at[2..].iter().all(|it| it[1] >= under));
    }
}
