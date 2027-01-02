//! The 3D scenes that an agent describes in a text (```` ```iso-scene ````): they are checked, built before one's eyes, and
//! one goes round them by hand. One that is wrong says what is to be corrected, and breaks nothing.

mod code;
mod flat;
mod gl;
mod made;
mod plan;
mod stage;

use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;

use gloo_timers::callback::Interval;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::components::A;
use po_scene::{Look, Picture, Scene, Show, Told};

pub use self::code::Code as CodeFromAbove;
pub use self::made::Made;
use self::plan::Plan;
use self::stage::{Clock, Drawn, Hand, Mark, Stage, numbers};
use super::{Sheet, icon};
use crate::tr;

/// More problems than this are counted.
const SAID: usize = 12;

impl Drawn for Scene {
    fn at(&self, look: &Look) -> Picture {
        Scene::at(self, look)
    }

    fn marks(&self, look: &Look, _wide: f64) -> Vec<Mark> {
        numbers(self.feet(look))
    }
}

/// A station, in words.
#[derive(Clone, PartialEq)]
struct Named {
    label: String,
    color: &'static str,
    /// How it stands.
    says: Option<String>,
    to: Option<String>,
}

/// What a block of a text shows.
#[component]
pub fn Shown(source: String) -> impl IntoView {
    match po_scene::read(&source) {
        Ok(Told::Plan(id)) => view! { <Plan id=id /> }.into_any(),
        Ok(Told::Structure(it)) => view! { <Made it=Signal::stored(Arc::from(it)) /> }.into_any(),
        Ok(Told::Code(asked)) => view! { <CodeFromAbove asked=*asked /> }.into_any(),
        Ok(Told::Show(show)) => view! { <Described show=show /> }.into_any(),
        Err(wrong) => view! { <Refused wrong=wrong source=source /> }.into_any(),
    }
}

/// A scene that is still being written.
pub fn comes() -> String {
    format!(
        "<p class=\"po-figure-says\">{}</p>",
        tr!("chatA-tools.viz.iso.composing")
    )
}

#[component]
fn Refused(wrong: Vec<String>, source: String) -> impl IntoView {
    let more = wrong.len().saturating_sub(SAID);
    view! {
        <div class="po-scene-refused" role="note">
            <p>{icon(lu::LuTriangleAlert)}{tr!("chatA-tools.viz.iso.refused")}</p>
            <ul dir="ltr">
                {wrong.into_iter().take(SAID).map(|it| view! { <li>{it}</li> }).collect_view()}
                {(more > 0).then(|| view! { <li dir="auto">{tr!("chatA-tools.viz.iso.moreProblems", count = more)}</li> })}
            </ul>
            <pre dir="ltr"><code>{source}</code></pre>
        </div>
    }
}

/// One scene, or the same work at several moments, one after the other.
#[component]
fn Described(show: Show) -> impl IntoView {
    let Show { scenes, each } = show;
    let many = scenes.len();
    let (n, is_led) = (RwSignal::new(0_usize), RwSignal::new(false));
    let (hand, clock) = (Hand::new(), Clock::new());
    let scenes = StoredValue::new(scenes);
    let goes = move |by: usize| {
        n.update(|n| *n = (*n + by) % many);
        clock.again();
    };
    if many > 1 {
        // Each is built again before one's eyes, until somebody chooses which one they look at. The time of a scene that
        // is far from what one sees does not go: neither does it.
        let turns = Interval::new(250, move || {
            if !is_led.get_untracked() && !clock.is_still.get_untracked() && clock.now() >= each {
                goes(1);
            }
        });
        let turns = StoredValue::new_local(Some(turns));
        on_cleanup(move || turns.dispose());
    }
    move || {
        let n = n.get();
        let scene = scenes.with_value(|all| all[n].clone());
        let named: Vec<Named> = scene
            .legend()
            .into_iter()
            .map(|it| Named {
                label: it.label,
                color: it.color,
                says: None,
                to: None,
            })
            .collect();
        let title = match scene.title.is_empty() {
            true => tr!("front.scene.title"),
            false => scene.title.clone(),
        };
        let caption = if scene.caption.is_empty() {
            title.clone()
        } else {
            scene.caption.clone()
        };
        let (title, label) = match many {
            1 => (title, caption),
            _ => (
                title.clone(),
                tr!(
                    "siteChat.vizIso.version",
                    label = caption,
                    index = n + 1,
                    total = many
                ),
            ),
        };
        let parts = scene.parts();
        let press = move |by: usize| {
            is_led.set(true);
            goes(by);
        };
        let turns = (many > 1).then(|| view! {
            <div class="po-scene-turns">
                <button type="button" class="po-icon-button" aria-label=tr!("front.ops.previous") on:click=move |_| press(many - 1)>{icon(lu::LuChevronLeft)}</button>
                <span>{format!("{} / {many}", n + 1)}</span>
                <button type="button" class="po-icon-button" aria-label=tr!("front.ops.next") on:click=move |_| press(1)>{icon(lu::LuChevronRight)}</button>
            </div>
        });
        view! {
            <Board scene=Rc::new(RefCell::new(scene)) changed=Trigger::new() title=Signal::stored(title) label=Signal::stored(label)
                hand=hand clock=clock named=Signal::stored(named) hidden=Signal::stored(0) parts=parts />
            {turns}
        }
    }
}

/// The scene in its frame, what can be done with it, and what each station is.
#[component]
fn Board(
    scene: Rc<RefCell<dyn Drawn>>,
    changed: Trigger,
    title: Signal<String>,
    /// All of it, for whoever does not see it.
    label: Signal<String>,
    hand: Hand,
    clock: Clock,
    named: Signal<Vec<Named>>,
    /// How many stations are not there.
    hidden: Signal<usize>,
    /// What one can look at alone.
    #[prop(optional)]
    parts: Vec<String>,
    /// It goes with something else: it is not built again.
    #[prop(optional)]
    is_live: bool,
    /// What else is said of it, under it.
    #[prop(optional, into)]
    says: Option<ViewFn>,
) -> impl IntoView {
    let is_wide = RwSignal::new(false);
    let scene = StoredValue::new_local(scene);
    let parts = StoredValue::new(parts);
    let stage = move |is_wide_one: bool| {
        view! { <Stage scene=scene.get_value() changed=changed label=label hand=hand clock=clock
        is_paused=Signal::derive(move || is_wide.get() != is_wide_one) is_wide=is_wide_one /> }
    };
    let again = move || {
        (!is_live && !clock.is_still.get()).then(|| view! {
            <button type="button" class="po-icon-button" aria-label=tr!("chatA-tools.viz.iso.rebuild") title=tr!("chatA-tools.viz.iso.rebuild")
                on:click=move |_| clock.again()>{icon(lu::LuRotateCcw)}</button>
        })
    };
    let words = move || {
        let named = named.get();
        let more = hidden.get();
        (!named.is_empty()).then(|| view! {
            <ol class="po-scene-named">
                {named.into_iter().enumerate().map(|(n, it)| view! {
                    <li>
                        <span class="po-scene-number" style:--po-tint=it.color aria-hidden="true">{n + 1}</span>
                        {match it.to {
                            Some(to) => view! { <A href=to attr:dir="auto">{it.label}</A> }.into_any(),
                            None => view! { <bdi>{it.label}</bdi> }.into_any(),
                        }}
                        {it.says.map(|says| view! { <small>{says}</small> })}
                    </li>
                }).collect_view()}
                {(more > 0).then(|| view! { <li class="po-scene-more">{tr!("chatA-tools.viz.iso.live.more", count = more)}</li> })}
            </ol>
        })
    };
    let close = Callback::new(move |()| is_wide.set(false));
    // What is laid out from what it is made of has its own depth.
    let has_depth = says.is_none();
    let says = StoredValue::new(says);
    let said = move || says.get_value().map(|it| it.run());
    view! {
        <figure class="po-figure po-scene" class=("po-scene--made", !has_depth)>
            <figcaption>
                <span dir="auto">{title}</span>
                {again}
                <button type="button" class="po-icon-button" aria-label=tr!("siteChat.viz.expandAria") title=tr!("siteChat.viz.expand")
                    on:click=move |_| is_wide.set(true)>{icon(lu::LuMaximize2)}</button>
            </figcaption>
            {stage(false)}
            {move || opens(hand, parts)}
            {said()}
            {words}
        </figure>
        {move || is_wide.get().then(|| view! {
            <div class="po-figure-wide">
                <Sheet title=title.get_untracked() on_close=close actions=move || views(hand, has_depth, again)>
                    {stage(true)}
                    {opens(hand, parts)}
                    {said()}
                    <p class="po-scene-hint">{tr!("front.scene.hint")}</p>
                    {words}
                </Sheet>
            </div>
        })}
    }
}

fn pressed(is_on: Signal<bool>, says: String, press: impl Fn() + 'static) -> impl IntoView {
    view! {
        <button type="button" class="po-chip" aria-pressed=move || is_on.get().to_string() on:click=move |_| press()>{says}</button>
    }
}

/// Its parts away from each other, its inside, and one of them alone.
fn opens(hand: Hand, parts: StoredValue<Vec<String>>) -> Option<impl IntoView> {
    let parts = parts.get_value();
    let mut known = HashSet::new();
    let named: Vec<(usize, String)> = parts
        .into_iter()
        .enumerate()
        .filter(|it| known.insert(it.1.clone()))
        .collect();
    let choose =
        move |event: web_sys::Event| hand.only.set(event_target_value(&event).parse().ok());
    (!named.is_empty()).then(|| view! {
        <div class="po-scene-opens">
            {(named.len() > 1).then(|| pressed(hand.apart.into(), tr!("siteChat.vizIso.explode"), move || hand.apart.update(|it| *it = !*it)))}
            {pressed(hand.cut.into(), tr!("siteChat.vizIso.cut"), move || hand.cut.update(|it| *it = !*it))}
            {(named.len() > 1).then(|| view! {
                <select class="vw-champ-saisie" aria-label=tr!("siteChat.vizIso.isolatePart") on:change=choose>
                    <option value="" selected=move || hand.only.get().is_none()>{tr!("siteChat.vizIso.allParts")}</option>
                    {named.into_iter().map(|(n, name)| view! {
                        <option value=n.to_string() selected=move || hand.only.get() == Some(n)>{name}</option>
                    }).collect_view()}
                </select>
            })}
        </div>
    })
}

/// From where one looks at it.
fn views<A: IntoView + 'static>(
    hand: Hand,
    has_depth: bool,
    again: impl Fn() -> A + Send + 'static,
) -> impl IntoView {
    use std::f64::consts::FRAC_PI_2;
    // How far each is from where one looks at first.
    let all = [
        (tr!("front.scene.angle"), 0.0, 0.0),
        (tr!("front.scene.above"), -0.36, 0.89),
        (tr!("front.scene.front"), -0.36, -0.46),
        (tr!("front.scene.side"), FRAC_PI_2 - 0.36, -0.46),
    ];
    let is_deep = Signal::derive(move || hand.is_deep.get() == Some(true));
    view! {
        <div class="po-scene-views">
            {all.map(|(says, around, over)| view! {
                <button type="button" class="po-chip" on:click=move |_| hand.looks(around, over)>{says}</button>
            }).collect_view()}
            {has_depth.then(|| pressed(is_deep, tr!("front.scene.depth"), move || hand.is_deep.set(Some(!is_deep.get_untracked()))))}
            {again}
        </div>
    }
}
