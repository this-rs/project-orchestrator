//! What something is made of, laid out from that: what its sizes, its heights and its colours say, and what is known of each
//! thing that one touches.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use leptos::prelude::*;
use po_scene::structure::{As, Note, Structure, heats};
use po_scene::{Look, Picture};
use wasm_bindgen::JsValue;

use super::Board;
use super::stage::{Clock, Drawn, Hand, Is, Mark};
use crate::texts;
use crate::tr;

/// More links than this are counted.
const LINKS: usize = 12;

/// What is on the stage: another one can take its place.
struct Held(Arc<Structure>);

impl Drawn for Held {
    fn at(&self, look: &Look) -> Picture {
        self.0.at(look)
    }

    fn marks(&self, look: &Look, wide: f64) -> Vec<Mark> {
        let one = |it: Note| Mark {
            at: it.at,
            text: it.text,
            is: if it.is_ground { Is::Ground } else { Is::Name },
        };
        self.0.notes(look, wide).into_iter().map(one).collect()
    }

    fn moves(&self, look: &Look) -> bool {
        self.0.moves(look)
    }

    fn is_chosen(&self) -> bool {
        true
    }

    fn under(&self, look: &Look, at: [f64; 2]) -> Option<usize> {
        self.0.under(look, at)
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

/// What one can do with the thing of this place.
pub type Acts = Callback<usize, AnyView>;

#[component]
pub fn Made(
    /// When it changes, the new one is built in the place of the other.
    #[prop(into)]
    it: Signal<Arc<Structure>>,
    #[prop(optional)] acts: Option<Acts>,
    /// Which one is chosen, when a list beside it says it too.
    #[prop(optional)]
    only: Option<RwSignal<Option<usize>>>,
    /// Where one is, over the rest.
    #[prop(optional, into)]
    place: Option<ViewFn>,
) -> impl IntoView {
    let first = it.get_untracked();
    let (mut hand, clock, changed) = (Hand::new(), Clock::new(), Trigger::new());
    hand.only = only.unwrap_or(hand.only);
    hand.only.set(first.chosen);
    let held = Rc::new(RefCell::new(Held(first)));
    Effect::new({
        let held = StoredValue::new_local(held.clone());
        move |_| {
            let new = it.get();
            let is_same = held.with_value(|held| Arc::ptr_eq(&held.borrow().0, &new));
            if is_same {
                return;
            }
            let chosen = new.chosen;
            held.with_value(|held| held.borrow_mut().0 = new);
            hand.looks(0.0, 0.0);
            hand.only.set(chosen);
            clock.again();
            changed.notify();
        }
    });
    let title = move || match it.with(|it| it.title.clone()) {
        it if it.is_empty() => tr!("front.scene.title"),
        it => it,
    };
    let caption = move || it.with(|it| it.caption.clone());
    let label = move || {
        Some(caption())
            .filter(|it| !it.is_empty())
            .unwrap_or_else(title)
    };
    let place = StoredValue::new(place);
    let says = move || {
        view! {
            {place.get_value().map(|it| it.run())}
            {move || Some(caption()).filter(|it| !it.is_empty()).map(|it| view! { <p class="po-made-says" dir="auto">{it}</p> })}
            {move || it.with(|it| measured(it))}
            <div class="po-made-about">
                {move || it.with(|it| choice(it, hand))}
                <div aria-live="polite">{move || it.with(|it| about(it, hand, acts))}</div>
            </div>
        }
    };
    view! {
        <Board scene=held changed=changed title=Signal::derive(title) label=Signal::derive(label)
            hand=hand clock=clock named=Signal::stored(Vec::new()) hidden=Signal::stored(0) says=says />
    }
}

/// All of its things, for whoever does not touch the scene.
fn choice(it: &Structure, hand: Hand) -> impl IntoView + use<> {
    let choose =
        move |event: web_sys::Event| hand.only.set(event_target_value(&event).parse().ok());
    let names = it.names().into_iter().enumerate();
    let value = move || hand.only.get().map(|it| it.to_string()).unwrap_or_default();
    view! {
        <select class="vw-champ-saisie" aria-label=tr!("front.scene.made.choose") on:change=choose prop:value=value>
            <option value="">{tr!("front.scene.made.choose")}</option>
            {names.map(|(n, name)| view! { <option value=n.to_string()>{name}</option> }).collect_view()}
        </select>
    }
}

/// Of what the sizes, the heights and the colours are.
fn measured(it: &Structure) -> Option<impl IntoView + use<>> {
    let [size, height, heat, _] = it.measures().map(ToString::to_string);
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

/// What is known of what is chosen.
fn about(it: &Structure, hand: Hand, acts: Option<Acts>) -> Option<impl IntoView + use<>> {
    let n = hand.only.get()?;
    let known = it.about(n)?;
    let [.., weight] = it.measures().map(ToString::to_string);
    let linked = |says: String, all: &[(usize, f64)]| {
        let more = all.len().saturating_sub(LINKS);
        let names = all.iter().take(LINKS).map(|(n, much)| {
            // How strong a link is, where it is said of what.
            let much = (!weight.is_empty()).then(|| number(*much));
            (*n, it.name(*n).to_string(), much)
        });
        let names: Vec<_> = names.collect();
        (!all.is_empty()).then(|| view! {
            <p class="po-made-links">
                <span>{says}</span>
                {names.into_iter().map(|(n, name, much)| view! {
                    <button type="button" class="po-chip" dir="auto" on:click=move |_| hand.only.set(Some(n))>
                        {name}{much.map(|it| view! { " " <small>{it}</small> })}
                    </button>
                }).collect_view()}
                {(more > 0).then(|| view! { <span>{tr!("chatA-tools.viz.iso.live.more", count = more)}</span> })}
            </p>
        })
    };
    let whole = known
        .inside
        .iter()
        .rev()
        .cloned()
        .collect::<Vec<_>>()
        .join(" / ");
    let is_linked = !known.to.is_empty() || !known.from.is_empty();
    Some(view! {
        <div class="po-made-card">
            <p class="po-made-name"><strong dir="auto">{known.label}</strong>
                {(!whole.is_empty()).then(|| view! { <small dir="auto">{whole}</small> })}
            </p>
            {(!known.text.is_empty()).then(|| view! { <p dir="auto">{known.text}</p> })}
            {(!known.measures.is_empty()).then(|| view! {
                <ul class="po-made-numbers">
                    {known.measures.into_iter().map(|(of, n)| view! { <li><b>{number(n)}</b>" "<span dir="auto">{of}</span></li> }).collect_view()}
                </ul>
            })}
            {linked(tr!("front.scene.made.to"), &known.to)}
            {linked(tr!("front.scene.made.from"), &known.from)}
            {(is_linked && !weight.is_empty()).then(|| view! { <p class="po-made-of" dir="auto">{tr!("front.scene.made.strength", of = weight)}</p> })}
            {acts.map(|it| it.run(n))}
        </div>
    })
}
