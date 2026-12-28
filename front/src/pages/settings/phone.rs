//! The way from a phone to this server: a code to scan, and how to keep it there as an application.

use leptos::prelude::*;
use po_contract::server::Addresses;
use qrcodegen::{QrCode, QrCodeEcc};

use super::{Section, reading, show};
use crate::api;
use crate::tr;
use crate::ui::{copied, use_notices};

fn is_so(what: &str) -> bool {
    let asked = window().match_media(what).ok().flatten();
    asked.is_some_and(|it| it.matches())
}

/// Already in an application, one has no use for it.
pub(super) fn is_of_use() -> bool {
    !is_so("(display-mode: standalone)") && !super::desktop::available()
}

/// The code, as the way that a pen would go: a square for each point, and how many there are on a side, with the empty edge
/// that a camera needs.
fn drawn(text: &str) -> Option<(String, i32)> {
    const EDGE: i32 = 4;
    let code = QrCode::encode_text(text, QrCodeEcc::Medium).ok()?;
    let side = code.size();
    let all = (0..side).flat_map(|y| (0..side).map(move |x| (x, y)));
    let dark = all.filter(|(x, y)| code.get_module(*x, *y));
    let way = dark.map(|(x, y)| format!("M{} {}h1v1h-1z", x + EDGE, y + EDGE));
    Some((way.collect(), side + 2 * EDGE))
}

/// Where a phone is sent: what its owner gave it, else what its network calls it.
fn ways(it: &Addresses) -> Vec<String> {
    let given = it.public_url.iter();
    let all = given.chain(&it.nearby);
    all.map(|it| format!("{}/next/", it.trim_end_matches('/')))
        .collect()
}

#[component]
pub(super) fn Phone() -> impl IntoView {
    let notices = use_notices();
    show(
        reading(|| api::get::<Addresses>("/api/server/addresses")),
        move |it| {
            let ways = ways(&it);
            let Some(first) = ways.first().cloned() else {
                return view! {
                    <Section title=tr!("front.phone.title")><p class="po-hint">{tr!("front.phone.closed")}</p></Section>
                }
                .into_any();
            };
            let is_plain = first.starts_with("http://");
            // One is on it: there is nothing to scan, and it is kept from there.
            let is_there = is_so("(hover: none) and (pointer: coarse)");
            let code = drawn(&first).map(|(way, side)| {
                view! {
                    <svg class="po-qr" viewBox=format!("0 0 {side} {side}") role="img" aria-label=tr!("front.phone.code", address = first.clone())
                        shape-rendering="crispEdges"><path d=way /></svg>
                }
            });
            let one = move |way: String| {
                let said = way.clone();
                view! {
                    <li><button type="button" class="po-link" dir="ltr" title=tr!("siteChat.providerState.copy")
                        on:click=move |_| copied(notices, way.clone(), tr!("front.phone.copied"))>{said}</button></li>
                }
            };
            view! {
                <Section title=tr!("front.phone.title")>
                    <div class="po-phone">
                        {code.filter(|_| !is_there)}
                        <div>
                            {(!is_there).then(|| view! { <p>{tr!("front.phone.scan")}</p> })}
                            <p>{tr!("front.phone.keep")}</p>
                            <ul>{ways.into_iter().map(one).collect_view()}</ul>
                            {is_plain.then(|| view! { <p class="po-hint">{tr!("front.phone.plain")}</p> })}
                        </div>
                    </div>
                </Section>
            }
            .into_any()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_phone_is_sent_to_the_given_address_first() {
        let it = Addresses {
            public_url: Some("https://po.example/".into()),
            is_open: true,
            nearby: vec!["http://mac.local:6680".into()],
        };
        let said = ["https://po.example/next/", "http://mac.local:6680/next/"];
        assert_eq!(ways(&it), said);
        assert!(ways(&Addresses::default()).is_empty());
    }

    #[test]
    fn a_code_has_its_three_corners_and_an_empty_edge() {
        let (way, side) = drawn("http://mac.local:6680/next/").unwrap();
        // 21 points on a side, and four more for each version.
        assert_eq!((side - 8 - 21) % 4, 0);
        let last = side - 5;
        for corner in [(4, 4), (last, 4), (4, last)] {
            assert!(way.contains(&format!("M{} {}h1", corner.0, corner.1)));
        }
        assert!(!way.contains("M3 ") && !way.contains(&format!("M{} ", side - 4)));
    }
}
