use leptos::prelude::*;

use super::Tone;

/// A share, from 0 to 1, in whole hundredths.
pub fn percent(share: f64) -> String {
    format!("{}%", (share.clamp(0.0, 1.0) * 100.0).round())
}

/// Something that is measured: its name, what it is, and what that means, in words.
pub struct Gauge {
    pub name: String,
    pub says: AnyView,
    /// How full it is, and whether that is good.
    pub level: Option<(f64, Tone)>,
    pub means: String,
}

#[component]
pub fn Gauges(all: Vec<Gauge>) -> impl IntoView {
    let one = |gauge: Gauge| {
        let level = gauge.level.map(|(share, tone)| {
            let filled = format!("width:{}", percent(share));
            view! { <span class=format!("po-level {}", tone.class()) aria-hidden="true"><span style=filled></span></span> }
        });
        view! {
            <div><dt>{gauge.name}</dt><dd>{gauge.says}</dd>{level}<p>{gauge.means}</p></div>
        }
    };
    view! { <dl class="po-gauges">{all.into_iter().map(one).collect_view()}</dl> }
}

/// The parts of a whole, round what one reads of it. It says nothing that the words beside it do not.
#[component]
pub fn Ring(
    /// How many each has, in the order in which they go round.
    parts: Vec<(usize, Tone)>,
    whole: usize,
    children: Children,
) -> impl IntoView {
    // So long is its circle: a hundredth of it is one.
    const RADIUS: f64 = 100.0 / std::f64::consts::TAU;
    let mut from = 0.0;
    let arc = |(n, tone): (usize, Tone)| {
        let share = 100.0 * n as f64 / whole.max(1) as f64;
        let (dash, start) = (format!("{share:.3} 100"), format!("{:.3}", -from));
        from += share;
        (n > 0).then(|| {
            view! { <circle class=tone.class() cx="20" cy="20" r=RADIUS stroke-dasharray=dash stroke-dashoffset=start /> }
        })
    };
    let arcs = parts.into_iter().map(arc).collect_view();
    view! {
        <div class="po-ring">
            <svg viewBox="0 0 40 40" aria-hidden="true"><circle cx="20" cy="20" r=RADIUS />{arcs}</svg>
            <b>{children()}</b>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_share_is_said_in_whole_hundredths() {
        assert_eq!(percent(0.0), "0%");
        assert_eq!(percent(0.666), "67%");
        assert_eq!(percent(1.7), "100%");
    }
}
