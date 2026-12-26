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
