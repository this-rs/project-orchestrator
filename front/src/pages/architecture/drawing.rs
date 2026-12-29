//! The components as a drawing: what needs others on the left, what they need on the right.

use std::collections::HashSet;
use std::fmt::Write as _;

use leptos::html;
use leptos::prelude::*;

use super::laid::{HIGH, Laid, WIDE, laid};
use super::{System, Tier, Touched, drawing_of, touched, what};
use crate::tr;

/// A name longer than this is cut: the box is as wide as the others.
const LETTERS: usize = 19;
/// What goes through a line, between two columns.
const ON_A_LINE: usize = 14;
/// Around the drawing, so that nothing touches its edge.
const EDGE: f64 = 12.0;

fn cut(text: &str, most: usize) -> String {
    match text.char_indices().nth(most) {
        Some(_) => {
            let kept: String = text.chars().take(most - 1).collect();
            format!("{}…", kept.trim_end())
        }
        None => text.to_string(),
    }
}

/// Straight in a column, and turning between two.
fn path(line: &[[f64; 2]]) -> String {
    let mut out = String::new();
    for (n, two) in line.chunks_exact(2).enumerate() {
        let ([x, y], [to_x, to_y]) = (two[0], two[1]);
        let half = (x + to_x) / 2.0;
        let begins = if n == 0 { 'M' } else { 'L' };
        let _ = write!(
            out,
            "{begins}{x:.1} {y:.1}C{half:.1} {y:.1} {half:.1} {to_y:.1} {to_x:.1} {to_y:.1}"
        );
    }
    out
}

/// The end of a line, where it comes to what is needed.
fn point(line: &[[f64; 2]]) -> String {
    let [.., before, [x, y]] = line else {
        return String::new();
    };
    let back = if before[0] <= *x { -7.0 } else { 7.0 };
    let from = x + back;
    format!(
        "M{from:.1} {:.1}L{x:.1} {y:.1}L{from:.1} {:.1}Z",
        y - 4.0,
        y + 4.0
    )
}

/// How a component is shown when one looks at another.
fn stands(it: usize, picked: usize, touched: &Touched) -> &'static str {
    if it == picked {
        "is-picked"
    } else if touched.falls.iter().any(|(other, _)| *other == it) {
        "is-stopped"
    } else if touched.lessens.contains(&it) {
        "is-lessened"
    } else if touched.needs.contains(&it) {
        "is-needed"
    } else {
        "is-aside"
    }
}

/// The same for a link: it carries the fall, or what is needed.
fn carries(link: (usize, usize), picked: usize, touched: &Touched) -> &'static str {
    let stops = |it: usize| touched.falls.iter().any(|(other, _)| *other == it);
    let down = link.1 == picked || stops(link.1);
    if down && stops(link.0) {
        "is-stopped"
    } else if down && touched.lessens.contains(&link.0) {
        "is-lessened"
    } else if (link.0 == picked || touched.needs.contains(&link.0))
        && touched.needs.contains(&link.1)
    {
        "is-needed"
    } else {
        "is-aside"
    }
}

#[component]
pub fn Drawn(
    system: StoredValue<System>,
    picked: Memo<Option<usize>>,
    pick: Callback<Option<usize>>,
) -> impl IntoView {
    let laid: Laid = system.with_value(|system| {
        let kinds = system.all.iter().map(|it| it.component.component_type);
        let comes_in: Vec<bool> = kinds.map(|it| Tier::of(it) == Tier::Entry).collect();
        laid(system.all.len(), &system.links, &comes_in)
    });
    let around = Memo::new(move |_| {
        let at = picked.get()?;
        Some((at, system.with_value(|system| touched(system, at))))
    });
    let [wide, high] = laid.size.map(|it| it + 2.0 * EDGE);
    let seen = format!("{} {} {wide:.0} {high:.0}", -EDGE, -EDGE);

    let mut drawn = HashSet::new();
    let lines = system.with_value(|system| {
        let links = system.links.iter().zip(&system.says).zip(&laid.lines);
        let one = |((link, says), line): ((&(usize, usize), &_), &Vec<[f64; 2]>)| {
            let says: &po_contract::components::Needs = says;
            // Two that say the same link are one line.
            if line.is_empty() || !drawn.insert(*link) {
                return None;
            }
            let link = *link;
            let how = move || {
                let carried = around.with(|it| {
                    let (at, touched) = it.as_ref()?;
                    Some(carries(link, *at, touched))
                });
                carried.unwrap_or_default()
            };
            let class = if says.required { "po-system-line" } else { "po-system-line is-optional" };
            let through = says.protocol.clone().filter(|it| !it.trim().is_empty());
            let middle = [(line[0][0] + line[1][0]) / 2.0, (line[0][1] + line[1][1]) / 2.0];
            Some(view! {
                <g class=move || format!("{class} {}", how())>
                    <path d=path(line) />
                    <path class="po-system-end" d=point(line) />
                    {through.map(|says| view! {
                        <text x=middle[0] y=middle[1] dy="-4"><title>{says.clone()}</title>{cut(&says, ON_A_LINE)}</text>
                    })}
                </g>
            })
        };
        links.filter_map(one).collect_view()
    });
    let its = StoredValue::new(laid.at);
    let boxes = system.with_value(|system| {
        let one = |(at, it): (usize, &super::PlacedComponent)| {
            let [x, y] = its.with_value(|its| its[at]);
            let how = move || {
                let stands = around.with(|it| {
                    let (picked, touched) = it.as_ref()?;
                    Some(stands(at, *picked, touched))
                });
                stands.unwrap_or_default()
            };
            let tier = Tier::of(it.component.component_type).class();
            let (name, what) = (it.component.name.clone(), what(it));
            let label = format!("{name}, {what}");
            let drawing = drawing_of(it.component.component_type).data;
            let types = move |event: web_sys::KeyboardEvent| match event.key().as_str() {
                "Enter" | " " => {
                    event.prevent_default();
                    pick.run(Some(at));
                }
                "Escape" => pick.run(None),
                _ => {}
            };
            view! {
                <g class=move || format!("po-system-box {tier} {}", how()) transform=format!("translate({x:.1} {y:.1})")
                    tabindex="0" role="button" aria-label=label aria-pressed=move || (picked.get() == Some(at)).to_string()
                    on:click=move |event| { event.stop_propagation(); pick.run(Some(at)) } on:keydown=types>
                    <title>{name.clone()}</title>
                    <rect width=WIDE height=HIGH rx="10" />
                    <path class="po-system-tier" d=format!("M4 14V{}", HIGH - 14.0) />
                    <svg class="po-system-icon" x="14" y="13" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                        stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" inner_html=drawing></svg>
                    <text x="36" y="25">{cut(&name, LETTERS)}</text>
                    <text class="po-system-what" x="16" y="43">{cut(&what, LETTERS + 7)}</text>
                </g>
            }
        };
        system.all.iter().enumerate().map(one).collect_view()
    });
    // The one that is looked at is brought in the frame, when it is out of it: an address leads to it, or the list below.
    let frame = NodeRef::<html::Div>::new();
    Effect::new(move |_| {
        let (Some(it), Some(frame)) = (picked.get(), frame.get()) else {
            return;
        };
        let seen = |start: i32, size: i32, whole: i32, from: f64, long: f64, of: f64| {
            let scale = f64::from(whole) / of;
            let (from, to) = ((from + EDGE) * scale, (from + EDGE + long) * scale);
            let (start, size) = (f64::from(start), f64::from(size));
            match from >= start && to <= start + size {
                true => start,
                false => ((from + to - size) / 2.0).max(0.0),
            }
        };
        let [x, y] = its.with_value(|its| its[it]);
        let to = web_sys::ScrollToOptions::new();
        to.set_left(seen(
            frame.scroll_left(),
            frame.client_width(),
            frame.scroll_width(),
            x,
            WIDE,
            wide,
        ));
        to.set_top(seen(
            frame.scroll_top(),
            frame.client_height(),
            frame.scroll_height(),
            y,
            HIGH,
            high,
        ));
        frame.scroll_to_with_scroll_to_options(&to);
    });
    // As large as it is, as long as there is room; smaller then, down to where one still reads it; then it slides.
    let style = format!("max-width: {wide:.0}px; min-width: {:.0}px", wide * 0.72);
    view! {
        <div class="po-system" node_ref=frame tabindex="0" role="region" aria-label=tr!("architecture.graphLabel")>
            <svg viewBox=seen style=style role="group" on:click=move |_| pick.run(None)>{lines}{boxes}</svg>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_drawn_from_one_to_the_other_with_its_point() {
        let line = [[0.0, 0.0], [10.0, 20.0], [30.0, 20.0], [40.0, 0.0]];
        let drawn = path(&line);
        assert!(drawn.starts_with("M0.0 0.0C5.0 0.0 5.0 20.0 10.0 20.0L30.0 20.0C"));
        assert_eq!(point(&line), "M33.0 -4.0L40.0 0.0L33.0 4.0Z");
        // One that comes back.
        assert_eq!(
            point(&[[40.0, 0.0], [0.0, 0.0]]),
            "M7.0 -4.0L0.0 0.0L7.0 4.0Z"
        );
        assert_eq!((path(&[]), point(&[])), (String::new(), String::new()));
    }

    #[test]
    fn a_long_name_is_cut_where_it_stops() {
        assert_eq!(cut("orchestrator", 22), "orchestrator");
        assert_eq!(cut("abcdef", 4), "abc…");
    }
}
