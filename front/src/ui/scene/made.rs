//! What something is made of, laid out from that: what its sizes, its heights and its colours say, and what is known of each
//! thing that one touches.

use std::cell::RefCell;
use std::rc::Rc;

use leptos::prelude::*;
use po_scene::structure::{As, Structure, heats};
use po_scene::{Look, Picture};
use wasm_bindgen::JsValue;

use super::Board;
use super::stage::{Clock, Drawn, Hand, Is, Mark};
use crate::texts;
use crate::tr;

/// More links than this are counted.
const LINKS: usize = 12;

impl Drawn for Structure {
    fn at(&self, look: &Look) -> Picture {
        Structure::at(self, look)
    }

    fn marks(&self, look: &Look, wide: f64) -> Vec<Mark> {
        let all = self.notes(look, wide).into_iter();
        let one = |it: po_scene::structure::Note| Mark {
            at: it.at,
            text: it.text,
            is: if it.is_ground { Is::Ground } else { Is::Name },
        };
        all.map(one).collect()
    }

    fn moves(&self, look: &Look) -> bool {
        Structure::moves(self, look)
    }

    fn is_chosen(&self) -> bool {
        true
    }

    fn under(&self, look: &Look, at: [f64; 2]) -> Option<usize> {
        Structure::under(self, look, at)
    }
}

/// As it is written in the language of whoever reads.
fn number(n: f64) -> String {
    let language = js_sys::Array::of1(&texts::current().language.tag.into());
    let format = js_sys::Intl::NumberFormat::new(&language, &js_sys::Object::new()).format();
    let said = format.call1(&JsValue::UNDEFINED, &n.into());
    said.ok()
        .and_then(|it| it.as_string())
        .unwrap_or(n.to_string())
}

#[component]
pub fn Made(it: Structure) -> impl IntoView {
    let title = match it.title.is_empty() {
        true => tr!("front.scene.title"),
        false => it.title.clone(),
    };
    let label = if it.caption.is_empty() {
        title.clone()
    } else {
        it.caption.clone()
    };
    let caption = StoredValue::new(it.caption.clone());
    let kept = StoredValue::new(it.clone());
    let (hand, clock) = (Hand::new(), Clock::new());
    let says = move || {
        view! {
            {caption.with_value(|it| (!it.is_empty()).then(|| view! { <p class="po-made-says" dir="auto">{it.clone()}</p> }))}
            {kept.with_value(measured)}
            <div class="po-made-about" aria-live="polite">{move || kept.with_value(|it| about(it, hand))}</div>
        }
    };
    view! {
        <Board scene=Rc::new(RefCell::new(it)) changed=Trigger::new() title=Signal::stored(title) label=Signal::stored(label)
            hand=hand clock=clock named=Signal::stored(Vec::new()) hidden=Signal::stored(0) says=says />
    }
}

/// Of what the sizes, the heights and the colours are.
fn measured(it: &Structure) -> Option<impl IntoView + use<>> {
    let [size, height, heat] = it.measures().map(ToString::to_string);
    let shape = match it.how {
        As::City => tr!("front.scene.made.ground"),
        As::Layers | As::Web => tr!("front.scene.made.size"),
    };
    // A height is only drawn where things stand on a ground.
    let is_high = !height.is_empty() && it.how == As::City;
    let most = it.hottest().map(number).unwrap_or_default();
    let one =
        |name: String, of: String| view! { <div><dt>{name}</dt><dd dir="auto">{of}</dd></div> };
    let is_any = !size.is_empty() || is_high || !heat.is_empty();
    is_any.then(|| view! {
        <dl class="po-made-measures">
            {(!size.is_empty()).then(|| one(shape, size))}
            {is_high.then(|| one(tr!("front.scene.made.height"), height))}
            {(!heat.is_empty()).then(|| view! {
                <div>
                    <dt>{tr!("front.scene.made.colour")}</dt>
                    <dd dir="auto">{heat}</dd>
                    <dd class="po-made-ramp" dir="ltr">"0"<i aria-hidden="true" style:background=format!("linear-gradient(to right, {})", heats().join(", "))></i>{most}</dd>
                </div>
            })}
        </dl>
    })
}

/// What is chosen, and the choice of another one.
fn about(it: &Structure, hand: Hand) -> impl IntoView + use<> {
    let only = hand.only.get();
    let choose =
        move |event: web_sys::Event| hand.only.set(event_target_value(&event).parse().ok());
    let known = only.and_then(|n| it.about(n));
    let linked = |says: String, all: &[usize]| {
        let more = all.len().saturating_sub(LINKS);
        let names: Vec<(usize, String)> = all
            .iter()
            .take(LINKS)
            .map(|n| (*n, it.name(*n).to_string()))
            .collect();
        (!all.is_empty()).then(|| view! {
            <p class="po-made-links">
                <span>{says}</span>
                {names.into_iter().map(|(n, name)| view! {
                    <button type="button" class="po-chip" dir="auto" on:click=move |_| hand.only.set(Some(n))>{name}</button>
                }).collect_view()}
                {(more > 0).then(|| view! { <span>{tr!("chatA-tools.viz.iso.live.more", count = more)}</span> })}
            </p>
        })
    };
    let card = known.map(|about| view! {
        <div class="po-made-card">
            <p class="po-made-name"><strong dir="auto">{about.label}</strong>
                {(!about.inside.is_empty()).then(|| view! { <small dir="auto">{about.inside.iter().rev().cloned().collect::<Vec<_>>().join(" / ")}</small> })}
            </p>
            {(!about.text.is_empty()).then(|| view! { <p dir="auto">{about.text}</p> })}
            {(!about.measures.is_empty()).then(|| view! {
                <ul class="po-made-numbers">
                    {about.measures.into_iter().map(|(of, n)| view! { <li><b>{number(n)}</b>" "<span dir="auto">{of}</span></li> }).collect_view()}
                </ul>
            })}
            {linked(tr!("front.scene.made.to"), &about.to)}
            {linked(tr!("front.scene.made.from"), &about.from)}
        </div>
    });
    let names = it.names();
    view! {
        <select class="vw-champ-saisie" aria-label=tr!("front.scene.made.choose") on:change=choose>
            <option value="" selected=only.is_none()>{tr!("front.scene.made.choose")}</option>
            {names.into_iter().enumerate().map(|(n, name)| view! { <option value=n.to_string() selected=only == Some(n)>{name}</option> }).collect_view()}
        </select>
        {card}
    }
}
