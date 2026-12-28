//! Where a scene is seen: its picture, its time, and what one does with it by hand.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use leptos::html;
use leptos::prelude::*;
use po_scene::{Look, Picture};
use wasm_bindgen::prelude::*;
use web_sys::{
    HtmlCanvasElement, IntersectionObserver, IntersectionObserverInit, KeyboardEvent, MouseEvent,
    PointerEvent, WheelEvent,
};

use super::flat;
use super::gl::Drawer;

/// What is on a stage.
pub trait Drawn {
    fn at(&self, look: &Look) -> Picture;
    /// Where the number of each station goes: from the left and from the top, 1 being all of it.
    fn feet(&self, look: &Look) -> Vec<[f64; 2]>;
}

/// How one looks at a scene. It is the same where it is small and where it is large.
#[derive(Clone, Copy)]
pub struct Hand {
    pub around: RwSignal<f64>,
    pub over: RwSignal<f64>,
    pub closer: RwSignal<f64>,
    pub aside: RwSignal<[f64; 2]>,
    pub is_deep: RwSignal<Option<bool>>,
    pub apart: RwSignal<bool>,
    pub cut: RwSignal<bool>,
    pub only: RwSignal<Option<usize>>,
}

impl Hand {
    pub fn new() -> Self {
        Self {
            around: RwSignal::new(0.0),
            over: RwSignal::new(0.0),
            closer: RwSignal::new(1.0),
            aside: RwSignal::new([0.0; 2]),
            is_deep: RwSignal::new(None),
            apart: RwSignal::new(false),
            cut: RwSignal::new(false),
            only: RwSignal::new(None),
        }
    }

    /// As it was at first, or from one side: how far round it, and how far over it.
    pub fn looks(self, around: f64, over: f64) {
        self.around.set(around);
        self.over.set(over);
        self.closer.set(1.0);
        self.aside.set([0.0; 2]);
    }

    fn turns(self, around: f64, over: f64) {
        self.around.update(|it| *it += around);
        self.over.update(|it| *it = (*it + over).clamp(-0.48, 0.89));
    }

    fn comes(self, by: f64) {
        self.closer.update(|it| *it = (*it * by).clamp(0.5, 5.0));
    }

    fn goes(self, x: f64, y: f64) {
        self.aside
            .update(|it| *it = [(it[0] + x).clamp(-2.0, 2.0), (it[1] + y).clamp(-2.0, 2.0)]);
    }

    fn look(self) -> Look {
        Look {
            around: self.around.get_untracked(),
            over: self.over.get_untracked(),
            closer: self.closer.get_untracked(),
            aside: self.aside.get_untracked(),
            is_deep: self.is_deep.get_untracked(),
            only: self.only.get_untracked(),
            cut: self.cut.get_untracked(),
            ..Look::default()
        }
    }

    fn track(self) {
        self.around.track();
        self.over.track();
        self.closer.track();
        self.aside.track();
        self.is_deep.track();
        self.apart.track();
        self.cut.track();
        self.only.track();
    }
}

/// The time of a scene: it only goes while somebody can see it.
#[derive(Clone, Copy)]
pub struct Clock {
    now: RwSignal<f64>,
    /// Here, nothing moves: it was not to, or there is no graphics card.
    pub is_still: RwSignal<bool>,
}

impl Clock {
    pub fn new() -> Self {
        Self {
            now: RwSignal::new(0.0),
            is_still: RwSignal::new(is_calm()),
        }
    }

    /// From the beginning: it is built again.
    pub fn again(self) {
        self.now.set(0.0);
    }

    pub fn now(self) -> f64 {
        self.now.get_untracked()
    }
}

/// Whether whoever looks asked for nothing to move.
fn is_calm() -> bool {
    let asked = window().match_media("(prefers-reduced-motion: reduce)");
    asked.ok().flatten().is_some_and(|it| it.matches())
}

/// At most so many pictures are drawn in a second: what moves here is slow, and a phone keeps its battery.
const EACH_MS: f64 = 31.0;
/// So many points of the screen for one of the page, and so many in all.
const FINEST: f64 = 2.0;
const POINTS: f64 = 1_800_000.0;

struct Film {
    canvas: HtmlCanvasElement,
    /// None: what one sees is drawn once, without the graphics card.
    drawer: Option<Drawer>,
    /// The last time that it was drawn, and that the clock went.
    drawn: f64,
    last: f64,
    apart: f64,
    /// It is to be drawn, even if nothing moves.
    is_asked: bool,
    /// How long the pictures take to come, when they come one after the other.
    slow: f64,
    fine: f64,
}

type Asks = Rc<dyn Fn()>;

/// `scene` is drawn as it is; when it changes, it is told by `changed`.
#[component]
pub fn Stage(
    scene: Rc<RefCell<dyn Drawn>>,
    changed: Trigger,
    #[prop(into)] label: Signal<String>,
    hand: Hand,
    clock: Clock,
    /// It is seen elsewhere, or not at all.
    #[prop(into)]
    is_paused: Signal<bool>,
    /// It has all of the page: a finger on it is for it.
    #[prop(optional)]
    is_wide: bool,
) -> impl IntoView {
    let room = NodeRef::<html::Div>::new();
    let (is_near, is_held) = (RwSignal::new(false), RwSignal::new(false));
    let scene = StoredValue::new_local(scene);
    // A conversation can hold many of them, and a browser few: the one that is far is not kept.
    Effect::new(move |_| {
        let Some(room) = room.get() else {
            return;
        };
        let heard = Closure::<dyn FnMut(js_sys::Array)>::new(move |all: js_sys::Array| {
            let last = all
                .pop()
                .unchecked_into::<web_sys::IntersectionObserverEntry>();
            is_near.try_set(last.is_intersecting());
        });
        let options = IntersectionObserverInit::new();
        options.set_root_margin("200px 0px");
        let heard_by = heard.as_ref().unchecked_ref();
        let Ok(observer) = IntersectionObserver::new_with_options(heard_by, &options) else {
            return is_near.set(true);
        };
        observer.observe(&room);
        let kept = StoredValue::new_local(heard);
        on_cleanup(move || {
            observer.disconnect();
            kept.dispose();
        });
    });
    let feet = RwSignal::new(Vec::<[f64; 2]>::new());
    let picture = move || {
        let scene = scene.get_value();
        is_near.get().then(|| view! { <Projected scene=scene changed=changed hand=hand clock=clock is_paused=is_paused feet=feet /> })
    };

    let fingers = StoredValue::new_local(HashMap::<i32, [f64; 2]>::new());
    let size = move || {
        room.get_untracked().map_or([1.0, 1.0], |it| {
            [
                f64::from(it.client_width()).max(1.0),
                f64::from(it.client_height()).max(1.0),
            ]
        })
    };
    let down = move |event: PointerEvent| {
        if event.pointer_type() == "mouse" && !matches!(event.button(), 0 | 2) {
            return;
        }
        fingers.update_value(|all| {
            all.insert(
                event.pointer_id(),
                [f64::from(event.client_x()), f64::from(event.client_y())],
            );
        });
        if let Some(room) = room.get_untracked() {
            let _ = room.set_pointer_capture(event.pointer_id());
        }
        is_held.set(true);
    };
    let moves = move |event: PointerEvent| {
        let now = [f64::from(event.client_x()), f64::from(event.client_y())];
        let [wide, high] = size();
        let gone = fingers.try_update_value(|all| {
            let before = *all.get(&event.pointer_id())?;
            let other = all
                .iter()
                .find(|it| *it.0 != event.pointer_id())
                .map(|it| *it.1);
            all.insert(event.pointer_id(), now);
            Some((before, other))
        });
        let Some((before, other)) = gone.flatten() else {
            return;
        };
        let (x, y) = (now[0] - before[0], now[1] - before[1]);
        if let Some(other) = other {
            // Two fingers: how far they are says how near it is, and their middle where it is.
            let far = |a: [f64; 2]| (a[0] - other[0]).hypot(a[1] - other[1]).max(1.0);
            hand.comes(far(now) / far(before));
            return hand.goes(-x / wide, y / high);
        }
        if event.shift_key() || event.buttons() == 2 {
            return hand.goes(-2.0 * x / wide, 2.0 * y / high);
        }
        // In a conversation, a finger that goes up or down reads on: only what goes aside turns it.
        let over = if event.pointer_type() == "touch" && !is_wide {
            0.0
        } else {
            y / high * 1.6
        };
        // What one holds goes where the hand goes.
        hand.turns(-x / wide * 3.2, over);
    };
    let up = move |event: PointerEvent| {
        fingers.update_value(|all| {
            all.remove(&event.pointer_id());
        });
        is_held.set(fingers.with_value(|all| !all.is_empty()));
    };
    let wheel = move |event: WheelEvent| {
        if is_wide || event.ctrl_key() || event.meta_key() {
            event.prevent_default();
            hand.comes((-event.delta_y() / 320.0).clamp(-0.4, 0.4).exp());
        }
    };
    let keys = move |event: KeyboardEvent| {
        const TURN: f64 = 0.14;
        if event.ctrl_key() || event.meta_key() || event.alt_key() {
            return;
        }
        match &*event.key() {
            "ArrowLeft" => hand.turns(TURN, 0.0),
            "ArrowRight" => hand.turns(-TURN, 0.0),
            "ArrowUp" => hand.turns(0.0, TURN),
            "ArrowDown" => hand.turns(0.0, -TURN),
            "+" | "=" => hand.comes(1.15),
            "-" => hand.comes(1.0 / 1.15),
            "0" => hand.looks(0.0, 0.0),
            _ => return,
        }
        event.prevent_default();
    };
    view! {
        <div node_ref=room class="po-stage" class=("po-stage--wide", is_wide) class=("po-stage--held", is_held) dir="ltr"
            role="group" tabindex="0" aria-label=label
            on:pointerdown=down on:pointermove=moves on:pointerup=up on:pointercancel=up
            on:wheel=wheel on:keydown=keys on:dblclick=move |_| hand.looks(0.0, 0.0)
            on:contextmenu=|event: MouseEvent| event.prevent_default()>
            {picture}
            {move || feet.get().into_iter().enumerate().map(|(n, [x, y])| view! {
                <span class="po-stage-foot" aria-hidden="true" style:left=format!("{:.2}%", x * 100.0) style:top=format!("{:.2}%", y * 100.0)>{n + 1}</span>
            }).collect_view()}
        </div>
    }
}

/// The picture itself, for as long as it is near what one sees.
#[component]
fn Projected(
    scene: Rc<RefCell<dyn Drawn>>,
    changed: Trigger,
    hand: Hand,
    clock: Clock,
    is_paused: Signal<bool>,
    feet: RwSignal<Vec<[f64; 2]>>,
) -> impl IntoView {
    let canvas = NodeRef::<html::Canvas>::new();
    let film = Rc::new(RefCell::new(None::<Film>));
    let frame = Rc::new(Cell::new(None::<i32>));
    let turn: Rc<RefCell<Option<Closure<dyn FnMut(f64)>>>> = Rc::default();

    let asks: Asks = Rc::new({
        let (frame, turn) = (frame.clone(), turn.clone());
        move || {
            if frame.get().is_none()
                && let Some(turn) = &*turn.borrow()
            {
                let asked = window().request_animation_frame(turn.as_ref().unchecked_ref());
                frame.set(asked.ok());
            }
        }
    });
    *turn.borrow_mut() = Some(Closure::new({
        let (film, frame, asks) = (film.clone(), frame.clone(), asks.clone());
        move |now: f64| {
            frame.set(None);
            if let Some(film) = &mut *film.borrow_mut() {
                let goes = !clock.is_still.get_untracked() && !is_paused.get_untracked();
                film.turn(now, &scene, hand, clock, feet, goes);
                if goes {
                    asks();
                }
            }
        }
    }));

    Effect::new({
        let (film, asks) = (film.clone(), asks.clone());
        move |_| {
            let Some(canvas) = canvas.get() else {
                return;
            };
            let drawer = Drawer::new(&canvas);
            if drawer.is_none() {
                clock.is_still.set(true);
            }
            *film.borrow_mut() = Some(Film {
                drawer,
                canvas,
                drawn: 0.0,
                last: 0.0,
                apart: 0.0,
                is_asked: true,
                slow: 0.0,
                fine: FINEST,
            });
            asks();
        }
    });
    // What one does, and what changes, is seen at once.
    Effect::new({
        let (film, asks) = (film.clone(), asks.clone());
        move |_| {
            hand.track();
            clock.now.track();
            changed.track();
            is_paused.track();
            if let Some(film) = &mut *film.borrow_mut() {
                film.is_asked = true;
            }
            asks();
        }
    });
    let sized = Closure::<dyn FnMut()>::new({
        let (film, asks) = (film.clone(), asks.clone());
        move || {
            if let Some(film) = &mut *film.borrow_mut() {
                film.is_asked = true;
            }
            asks();
        }
    });
    let sizes = web_sys::ResizeObserver::new(sized.as_ref().unchecked_ref()).ok();
    let watched = StoredValue::new_local((sizes, sized));
    Effect::new(move |_| {
        if let Some(canvas) = canvas.get() {
            watched.with_value(|it| it.0.as_ref().inspect(|it| it.observe(&canvas)).is_some());
        }
    });
    let kept = StoredValue::new_local((film.clone(), asks));
    let ends = StoredValue::new_local(move || {
        if let Some(asked) = frame.take() {
            let _ = window().cancel_animation_frame(asked);
        }
        film.borrow_mut().take();
        // It holds who asks for it, and who asks holds it.
        let turn = turn.borrow_mut().take();
        drop(turn);
    });
    on_cleanup(move || {
        watched.with_value(|it| it.0.as_ref().inspect(|it| it.disconnect()).is_some());
        ends.with_value(|ends| ends());
        feet.try_set(Vec::new());
    });
    // Where a browser took it back, what was sent to the graphics card is sent again.
    let lost = move |event: web_sys::Event| event.prevent_default();
    let found = move |_: web_sys::Event| {
        kept.with_value(|(film, asks)| {
            if let Some(film) = &mut *film.borrow_mut() {
                (film.drawer, film.is_asked) = (Drawer::new(&film.canvas), true);
            }
            asks();
        });
    };
    view! {
        <canvas node_ref=canvas on:webglcontextlost=lost on:webglcontextrestored=found></canvas>
    }
}

impl Film {
    fn turn(
        &mut self,
        now: f64,
        scene: &Rc<RefCell<dyn Drawn>>,
        hand: Hand,
        clock: Clock,
        feet: RwSignal<Vec<[f64; 2]>>,
        goes: bool,
    ) {
        let since = now - self.drawn;
        if !self.is_asked && since < EACH_MS {
            return;
        }
        let passed = ((now - self.last) / 1_000.0).clamp(0.0, 0.1);
        self.last = now;
        if goes {
            clock.now.update_untracked(|it| *it += passed);
            // On a machine that has no graphics card, each picture is long: it is drawn with fewer points.
            self.slow += (since.min(400.0) - self.slow) * 0.1;
            if self.slow > 110.0 && self.fine > 1.0 {
                (self.fine, self.slow) = (1.0, 0.0);
            }
        }
        let far = f64::from(u8::from(hand.apart.get_untracked()));
        self.apart = if goes {
            self.apart + (far - self.apart) * (passed * 7.0).min(1.0)
        } else {
            far
        };

        let (wide, high) = (
            f64::from(self.canvas.client_width()),
            f64::from(self.canvas.client_height()),
        );
        if wide < 2.0 || high < 2.0 {
            return;
        }
        let fine = window()
            .device_pixel_ratio()
            .clamp(1.0, self.fine)
            .min((POINTS / wide / high).sqrt());
        let size = [wide * fine, high * fine].map(|it| it.round() as i32);
        if [self.canvas.width() as i32, self.canvas.height() as i32] != size {
            self.canvas.set_width(size[0] as u32);
            self.canvas.set_height(size[1] as u32);
        }
        let look = Look {
            seconds: clock.now(),
            is_still: clock.is_still.get_untracked(),
            aspect: wide / high,
            apart: self.apart,
            ..hand.look()
        };
        let scene = scene.borrow();
        let picture = scene.at(&look);
        match &mut self.drawer {
            Some(drawer) => {
                if let Err(why) = drawer.draw(&picture, size) {
                    web_sys::console::warn_2(&"a 3D scene cannot be drawn:".into(), &why);
                }
            }
            None => {
                flat::draw(&self.canvas, &picture);
            }
        }
        let now_at = scene.feet(&look);
        let near =
            |a: &[f64; 2], b: &[f64; 2]| (a[0] - b[0]).abs() < 5e-4 && (a[1] - b[1]).abs() < 5e-4;
        let same = feet.with_untracked(|old| {
            old.len() == now_at.len() && old.iter().zip(&now_at).all(|(a, b)| near(a, b))
        });
        if !same {
            feet.set(now_at);
        }
        self.drawn = now;
        self.is_asked = false;
    }
}
