//! `#` while one writes: what the server knows under these letters, and its name in the text once one chose it. `@` is for
//! who does something: a persona, a skill.

use std::collections::HashMap;

use gloo_timers::future::TimeoutFuture;
use leptos::html;
use leptos::prelude::*;
use po_contract::conversations::Point;
use serde::Deserialize;
use uuid::Uuid;

use super::draft;
use super::given::Thing;
use crate::api::{self, with_query};
use crate::reading::{Answer, reading};
use crate::shell::Here;
use crate::talk::naming::{self, Asked, Kind, MOST, Named, byte_at, units_before};
use crate::ui::{icon, stands, things, words};
use crate::{tr, trn};

/// One waits for the next letter so long before one asks, in milliseconds.
const BETWEEN: u32 = 150;

#[derive(Clone, PartialEq, Deserialize)]
struct Kinds {
    kinds: Vec<Kind>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Within {
    #[serde(default)]
    pub id: Option<Uuid>,
    pub name: String,
}

/// Something that the server found.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Seen {
    pub kind: String,
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub subtitle: Option<String>,
    #[serde(default)]
    pub project: Option<Within>,
    #[serde(default)]
    pub entity_status: Option<String>,
}

#[derive(Deserialize)]
pub struct SeenPage {
    pub items: Vec<Seen>,
}

#[derive(Debug, Clone, PartialEq, Default)]
enum Found {
    #[default]
    Nothing,
    /// Those of the letters before stay there, and none of them can be chosen.
    Asks(Vec<Seen>),
    There(Vec<Seen>),
    Failed(String),
}

#[derive(Clone, Copy)]
pub struct Namer {
    text: RwSignal<String>,
    field: NodeRef<html::Textarea>,
    kinds: Memo<Vec<Kind>>,
    /// Whether one knows which ones the server has: they were read, or they cannot be.
    are_read: Memo<bool>,
    /// Where one writes, in bytes.
    at: RwSignal<usize>,
    /// The sign that one said no to.
    left: RwSignal<Option<usize>>,
    /// The kind that one keeps, of those that the sign has.
    only: RwSignal<Option<String>>,
    chosen: RwSignal<usize>,
    found: RwSignal<Found>,
    asked: Memo<Option<Asked>>,
    /// What those that one chose are called.
    called: RwSignal<HashMap<(String, String), String>>,
    /// What came of a choice, when it is not what one expects.
    says: RwSignal<Option<String>>,
    project: Signal<Option<Uuid>>,
}

impl Namer {
    pub fn new(
        text: RwSignal<String>,
        field: NodeRef<html::Textarea>,
        project: Signal<Option<Uuid>>,
    ) -> Self {
        let here = Here::using();
        let read = reading(|| api::get::<Kinds>("/api/refs/kinds"));
        // A server that knows none of them has none to propose.
        let kinds = Memo::new(move |_| {
            let all = read.ready().map(|it| it.kinds).unwrap_or_default();
            all.into_iter()
                .filter(|it| it.searchable)
                .collect::<Vec<_>>()
        });
        let are_read = Memo::new(move |_| !matches!(&*read.state.read(), Answer::Waiting));
        let (at, left) = (RwSignal::new(0), RwSignal::new(None));
        let asked = Memo::new(move |_| {
            let asked = naming::asked(&text.read(), at.get(), &kinds.read())?;
            let any = kinds
                .read()
                .iter()
                .any(|it| it.sigil.starts_with(asked.sign));
            (any && left.get() != Some(asked.start)).then_some(asked)
        });
        let it = Self {
            text,
            field,
            kinds,
            are_read,
            at,
            left,
            only: RwSignal::new(None),
            chosen: RwSignal::new(0),
            found: RwSignal::new(Found::Nothing),
            asked,
            called: RwSignal::new(draft::names()),
            says: RwSignal::new(None),
            project,
        };
        let count = StoredValue::new(0u32);
        Effect::new(move |before: Option<bool>| {
            let asked = asked.get();
            let now = count.try_update_value(|it| {
                *it += 1;
                *it
            });
            let Some(asked) = asked else {
                it.found.set(Found::Nothing);
                it.only.set(None);
                return false;
            };
            let kinds = asked.kind.clone().or_else(|| it.only.get());
            let kinds = kinds.unwrap_or_else(|| {
                let all = it.kinds.read();
                let all = all.iter().filter(|it| it.sigil.starts_with(asked.sign));
                all.map(|it| it.kind.as_str()).collect::<Vec<_>>().join(",")
            });
            let (project, slug) = (it.project.get().map(|it| it.to_string()), here.slug.get());
            it.chosen.set(0);
            it.found.update(|found| {
                *found = Found::Asks(match std::mem::take(found) {
                    Found::Asks(all) | Found::There(all) => all,
                    _ => Vec::new(),
                });
            });
            let first = before != Some(true);
            leptos::task::spawn_local(async move {
                if !first {
                    TimeoutFuture::new(BETWEEN).await;
                }
                let is_last = move || count.try_get_value() == now;
                if !is_last() {
                    return;
                }
                let query = [
                    ("q", Some(asked.said.as_str())),
                    ("kinds", Some(kinds.as_str())),
                    ("limit", Some("12")),
                    ("project_id", project.as_deref()),
                    ("workspace_slug", project.is_none().then_some(slug.as_str())),
                ];
                let found = api::get::<SeenPage>(&with_query("/api/refs/search", &query)).await;
                if is_last() {
                    it.found.try_set(match found {
                        Ok(page) => Found::There(page.items),
                        Err(why) => Found::Failed(why.said()),
                    });
                }
            });
            true
        });
        it
    }

    /// Where one writes changed: a letter, an arrow, a press.
    pub fn moves(self) {
        let Some(field) = self.field.get_untracked() else {
            return;
        };
        let end = field.selection_end().ok().flatten().unwrap_or_default();
        let at = self.text.with_untracked(|text| byte_at(text, end));
        if self.at.get_untracked() != at {
            self.at.set(at);
        }
    }

    /// One looks at something else: nothing is looked for. Back there, it is again.
    pub fn leaves(self) {
        // A field that goes away says that one left it.
        if let Some(asked) = self.asked.try_get_untracked() {
            self.left.set(asked.map(|it| it.start));
        }
    }

    pub fn comes_back(self) {
        self.left.set(None);
        self.moves();
    }

    fn named(self) -> Vec<Named> {
        naming::named(&self.text.read(), &self.kinds.read())
    }

    /// What goes with the message, each of them once.
    pub fn points(self) -> Vec<Point> {
        let all = untrack(move || self.named());
        let mut points: Vec<Point> = Vec::new();
        for Named { kind, id, .. } in all {
            let is_known = |it: &Point| it.kind == kind && it.id == id;
            if points.len() < MOST && !points.iter().any(is_known) {
                points.push(Point { kind, id });
            }
        }
        points
    }

    fn writes(self, text: String, at: usize) {
        let units = units_before(&text, at);
        self.text.set(text);
        self.at.set(at);
        let field = self.field;
        // The field has the text after this.
        request_animation_frame(move || {
            if let Some(field) = field.try_get_untracked().flatten() {
                let _ = field.focus();
                let _ = field.set_selection_range(units, units);
            }
        });
    }

    /// Whether a name can go in what one writes. It is asked again when one knows.
    pub fn is_ready(self) -> bool {
        self.are_read.get()
    }

    /// How a thing is named in a text. None: the server does not know such things.
    pub fn name_of(self, it: &Thing) -> Option<String> {
        self.kinds.with_untracked(|all| {
            let kind = all.iter().find(|one| one.kind == it.kind)?;
            Some(format!("{}{}:{}", kind.sigil, it.kind, it.id))
        })
    }

    /// What one began to write is there again after a reload, and so is what it names.
    fn is_called(self, kind: String, id: String, name: String) {
        draft::names_one(&kind, &id, &name);
        self.called.update(|all| {
            all.insert((kind, id), name);
        });
    }

    /// Something of the app goes in what one writes, at its end.
    pub fn takes_in(self, it: Thing) {
        let Some(name) = self.name_of(&it) else {
            return self.says.set(Some(tr!("front.chat.given.unknown")));
        };
        let label = it.name.unwrap_or_else(|| things::short(&it.kind, &it.id));
        let points = self.points();
        let is_there = points
            .iter()
            .any(|one| one.kind == it.kind && one.id.eq_ignore_ascii_case(&it.id));
        if !is_there && points.len() >= MOST {
            return self
                .says
                .set(Some(tr!("chatA-input.composer.maxRefs", max = MOST)));
        }
        self.says
            .set(is_there.then(|| tr!("chatA-input.composer.alreadyIn", label = label)));
        self.is_called(it.kind, it.id, label);
        let text = self.text.get_untracked();
        let text = match is_there {
            true => text,
            false => naming::with_one_more(&text, &name),
        };
        let end = text.len();
        self.writes(text, end);
    }

    fn picks(self, it: Seen) {
        let Some(asked) = self.asked.get_untracked() else {
            return;
        };
        let points = self.points();
        let is_there = points
            .iter()
            .any(|one| one.kind == it.kind && one.id == it.id);
        if !is_there && points.len() >= MOST {
            return self
                .says
                .set(Some(tr!("chatA-input.composer.maxRefs", max = MOST)));
        }
        let says = is_there.then(|| tr!("chatA-input.composer.alreadyIn", label = it.label));
        self.says.set(says);
        let sign = asked.sign;
        let name = match is_there {
            true => String::new(),
            false => format!("{sign}{}:{}", it.kind, it.id),
        };
        let (text, at) = self
            .text
            .with_untracked(|text| naming::with_name(text, &asked, &name));
        self.is_called(it.kind, it.id, it.label);
        self.writes(text, at);
    }

    /// `true`: the key was for what is looked for, and not for the text.
    pub fn takes(self, event: &web_sys::KeyboardEvent) -> bool {
        self.moves();
        if self.asked.get_untracked().is_some() {
            let found = self.found.get_untracked();
            let (all, is_there) = match &found {
                Found::There(all) => (all.as_slice(), true),
                Found::Asks(all) => (all.as_slice(), false),
                _ => (&[][..], false),
            };
            let taken = match event.key().as_str() {
                "ArrowDown" | "ArrowUp" if !all.is_empty() => {
                    let step = if event.key() == "ArrowDown" {
                        1
                    } else {
                        all.len() - 1
                    };
                    self.chosen.update(|it| *it = (*it + step) % all.len());
                    true
                }
                "Enter" | "Tab" if is_there && !all.is_empty() => {
                    self.picks(all[self.chosen.get_untracked().min(all.len() - 1)].clone());
                    true
                }
                // Those of the letters before are still there: nothing is chosen among them, and nothing is sent either.
                "Enter" | "Tab" => !all.is_empty(),
                "Escape" => {
                    event.stop_propagation();
                    self.leaves();
                    true
                }
                _ => false,
            };
            if taken {
                event.prevent_default();
                return true;
            }
        }
        // A name goes in one piece.
        let is_a_point = self.field.get_untracked().is_some_and(|it| {
            it.selection_start().ok().flatten() == it.selection_end().ok().flatten()
        });
        if event.key() == "Backspace" && is_a_point {
            let at = self.at.get_untracked();
            let named = untrack(move || self.named())
                .into_iter()
                .find(|it| it.end == at);
            if let Some(it) = named {
                event.prevent_default();
                let text = self
                    .text
                    .with_untracked(|text| format!("{}{}", &text[..it.start], &text[it.end..]));
                self.writes(text, it.start);
                return true;
            }
        }
        false
    }
}

/// What the field says of the list, for whoever does not see it.
pub fn list_id() -> &'static str {
    "po-namer-list"
}

fn option_id(rank: usize) -> String {
    format!("po-namer-{rank}")
}

impl Namer {
    pub fn is_open(self) -> bool {
        self.asked.read().is_some()
    }

    pub fn option(self) -> Option<String> {
        let any = matches!(&*self.found.read(), Found::There(all) if !all.is_empty());
        (self.is_open() && any).then(|| option_id(self.chosen.get()))
    }
}

/// What was found, over what one writes.
#[component]
pub fn Proposed(namer: Namer) -> impl IntoView {
    let all = Memo::new(move |_| match &*namer.found.read() {
        Found::Asks(all) | Found::There(all) => all.clone(),
        _ => Vec::new(),
    });
    let sign = Memo::new(move |_| namer.asked.read().as_ref().map(|it| it.sign));
    let kinds = move || {
        let kinds = namer.kinds.read();
        let sign = sign.get();
        let of = |it: &&Kind| sign.is_some_and(|sign| it.sigil.starts_with(sign));
        kinds
            .iter()
            .filter(of)
            .map(|it| it.kind.clone())
            .collect::<Vec<_>>()
    };
    let chip = move |kind: Option<String>| {
        let says = match &kind {
            Some(kind) => words::spelled(&things::kind_of(kind)),
            None => tr!("chatA-input.refs.picker.all"),
        };
        let is_it = {
            let kind = kind.clone();
            move || *namer.only.read() == kind
        };
        view! {
            <button type="button" class="po-chip" aria-pressed=move || is_it().to_string()
                on:click=move |_| namer.only.set(kind.clone())>{says}</button>
        }
    };
    let chips = move || {
        // `#rfc …` says which one already.
        let is_said = namer
            .asked
            .read()
            .as_ref()
            .is_some_and(|it| it.kind.is_some());
        let kinds = kinds();
        (!is_said && kinds.len() > 1).then(|| {
            let all = kinds.into_iter().map(|it| chip(Some(it))).collect_view();
            view! {
                <div class="po-namer-kinds" role="group" aria-label=tr!("chatA-input.refs.picker.filterByKind")>{chip(None)}{all}</div>
            }
        })
    };
    let one = move |(rank, it): (usize, Seen)| {
        let is_chosen = Memo::new(move |_| namer.chosen.get() == rank);
        let option = NodeRef::<html::Li>::new();
        Effect::new(move |_| {
            if is_chosen.get()
                && let Some(option) = option.get()
            {
                let nearest = web_sys::ScrollIntoViewOptions::new();
                nearest.set_block(web_sys::ScrollLogicalPosition::Nearest);
                option.scroll_into_view_with_scroll_into_view_options(&nearest);
            }
        });
        let more = [
            Some(words::spelled(&things::kind_of(&it.kind))),
            it.project.as_ref().map(|it| it.name.clone()),
            it.subtitle.clone(),
        ];
        let more = more
            .into_iter()
            .flatten()
            .filter(|it| !it.trim().is_empty());
        let more = more.collect::<Vec<_>>().join(" · ");
        let status = it.entity_status.as_deref();
        let status = status.map(|status| stands(&it.kind, status));
        let (drawing, label) = (things::drawing_of(&it.kind), it.label.clone());
        view! {
            <li node_ref=option id=option_id(rank) role="option" aria-selected=move || is_chosen.get().to_string()
                on:mousemove=move |_| if namer.chosen.get_untracked() != rank { namer.chosen.set(rank) }
                on:click=move |_| namer.picks(it.clone())>
                {icon(drawing)}<span><bdi>{label}</bdi><small>{more}</small></span>{status}
            </li>
        }
    };
    let says = move || match &*namer.found.read() {
        Found::Failed(why) => why.clone(),
        Found::There(all) if all.is_empty() => match sign.get() {
            Some('@') if namer.project.read().is_none() => {
                tr!("chatA-input.refs.picker.needsProject")
            }
            _ => tr!("chatA-input.refs.picker.noResults"),
        },
        Found::There(all) => trn!(
            "chatA-input.refs.picker.resultsOne",
            "chatA-input.refs.picker.resultsMany",
            all.len()
        ),
        _ => tr!("chatA-input.refs.picker.searching"),
    };
    let is_quiet = move || matches!(&*namer.found.read(), Found::There(all) if !all.is_empty());
    view! {
        <Show when=move || namer.is_open()>
            // The field keeps what one types: nothing here takes it away.
            <div class="po-namer" on:mousedown=|event| event.prevent_default()>
                {chips}
                <ul id=list_id() role="listbox" aria-label=tr!("chatA-input.composer.references")
                    aria-busy=move || matches!(&*namer.found.read(), Found::Asks(_)).to_string()>
                    <For each=move || all.get().into_iter().enumerate() key=|(rank, it)| (*rank, it.kind.clone(), it.id.clone()) let(it)>{one(it)}</For>
                </ul>
                <p role="status" class:po-unseen=is_quiet>{says}</p>
            </div>
        </Show>
    }
}

/// Those that the text names, by what they are called: a number says nothing to anybody.
#[component]
pub fn Pointing(namer: Namer) -> impl IntoView {
    let all = Memo::new(move |_| {
        let mut all: Vec<(String, String)> = Vec::new();
        for Named { kind, id, .. } in namer.named() {
            if !all.iter().any(|it| it.0 == kind && it.1 == id) {
                all.push((kind, id));
            }
        }
        all
    });
    let one = move |(kind, id): (String, String)| {
        let drawing = things::drawing_of(&kind);
        let name = {
            let of = (kind.clone(), id.clone());
            move || {
                let known = namer.called.read().get(&of).cloned();
                known.unwrap_or_else(|| things::short(&of.0, &of.1))
            }
        };
        let label = {
            let name = name.clone();
            move || tr!("chatA-input.attachments.removeAria", name = name())
        };
        let removes = move |_| {
            let text = namer.text.with_untracked(|text| {
                naming::without(text, &kind, &id, &namer.kinds.read_untracked())
            });
            let at = text.len();
            namer.writes(text, at);
        };
        view! {
            <li class="po-pointed">{icon(drawing)}<bdi>{name}</bdi>
                <button type="button" class="po-icon-button" aria-label=label on:click=removes>{icon(icondata_lu::LuX)}</button>
            </li>
        }
    };
    view! {
        <Show when=move || !all.read().is_empty()>
            <ul class="po-pointing" aria-label=tr!("chatA-input.composer.references")>
                <For each=move || all.get() key=|it| it.clone() let(it)>{one(it)}</For>
            </ul>
        </Show>
        {move || namer.says.get().map(|says| view! { <p class="po-composer-hint" role="status">{says}</p> })}
    }
}
