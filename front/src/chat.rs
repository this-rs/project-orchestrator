//! The chat. It is beside every page, or over it when one wants all the room: no page holds it.
//!
//! Which conversation is there, and how it is seen, stays in the address of whatever page is under it
//! (`?chat=…&chatView=…`): a reload finds it again, and so does somebody whom one sends the address to. The names are those
//! of the React screens, so that one passes from the ones to the others with the same conversation.

mod address;
mod anchors;
mod around;
mod asks;
mod attach;
mod beside;
mod call;
mod called;
mod cited;
mod compacts;
mod composer;
mod demands;
mod doing;
mod draft;
mod engine;
mod export;
mod files;
mod from_here;
mod given;
mod head;
mod heard;
mod held;
mod list;
mod look;
mod namer;
mod panel;
mod permit;
mod piece;
mod ran;
mod rename;
mod row;
mod said;
mod scope;
mod stops;
mod times;
mod tool;
mod tree;
mod trouble;
mod welcome;

use leptos::prelude::*;
use uuid::Uuid;

use crate::talk::naming;
use crate::tr;
use crate::ui::{things, words};
use po_contract::conversations::{ConversationSeen, SessionSeen};

pub use address::{asked, with};
pub use beside::ticks;
pub use call::tool_named;
pub use demands::Secret;
pub use doing::doing;
pub use draft::forget_all as forget_drafts;
pub use engine::{Quota, unusable};
pub use from_here::AskHere;
pub use list::List;
pub use panel::{Panel, Toggle, opens_what_is_pressed};
pub use piece::lasts;
pub use ran::Executions;
pub use row::short_model;
pub use tool::does;

const SESSIONS: &str = "/api/chat/sessions";

fn at(id: Uuid) -> String {
    format!("{SESSIONS}/{id}")
}

/// What it is called: by what it began with when nobody named it.
fn title(it: &ConversationSeen) -> String {
    title_of(&it.session).unwrap_or_else(|| {
        let id = it.session.id.to_string();
        tr!("siteRest.sessions.untitled", id = &id[..8])
    })
}

/// The same, for whoever says otherwise that nobody named it.
pub fn title_of(it: &SessionSeen) -> Option<String> {
    let named = it.title.as_deref().filter(|it| !it.trim().is_empty())?;
    Some(bare(named))
}

/// A line that was made of a message, without the numbers of what it names.
fn bare(text: &str) -> String {
    naming::without_numbers(text, things::kind_of)
}

/// What a conversation is called in a line, whatever was made of its first message: one that nobody named can begin with
/// marks that are not its words.
pub fn called(text: &str) -> Option<String> {
    words::title(text).map(|it| bare(&it))
}

/// How the chat is seen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum View {
    #[default]
    Closed,
    /// Next to the page.
    Beside,
    /// Over it: the conversations on one side, the one that is read on the other.
    Whole,
}

/// What is beside the conversation that is read, when one asks for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Aside {
    /// Those that come from the same one.
    Tree,
    /// When everything happened in it.
    Times,
}

/// From so wide a window on, there is room for it next to the conversation. Under that, it is over it.
const ROOM_FOR_ASIDE: f64 = 1180.0;

/// The narrowest and the widest it is beside a page, and how it opens the first time.
const WIDTHS: (f64, f64, f64) = (320.0, 800.0, 400.0);
const WIDTH_KEPT_AT: &str = "po.chat.width";

#[derive(Clone, Copy)]
pub struct Chat {
    pub view: RwSignal<View>,
    /// The one that is there. None: one that has not begun.
    pub id: RwSignal<Option<Uuid>>,
    width: RwSignal<f64>,
    /// Where there is no room for both, the conversations are in the place of the one that is read.
    lists: RwSignal<bool>,
    /// Where one that begins opens: a project, by its id, `none`, or all of the workspace when it is empty.
    scope: RwSignal<String>,
    /// The message that one looked for in it, until it is there.
    sought: RwSignal<Option<(Uuid, heard::Sought)>>,
    /// What the one that begins runs on.
    wants: RwSignal<engine::Wants>,
    /// Something wrote in the place of whoever writes: the cursor goes there.
    writes: Trigger,
    /// A thing of the app that goes in what one writes, until it is there.
    given: RwSignal<Option<given::Thing>>,
    /// The one that is dragged in this page, and whether it is over the chat.
    carried: RwSignal<Option<given::Thing>>,
    over: RwSignal<bool>,
    /// One asks something from the page: about this, or about nothing of it.
    asks_about: RwSignal<Option<Option<given::Thing>>>,
    /// What one asked there, until the conversation that it opens has it.
    asked: RwSignal<Option<from_here::Question>>,
    aside: RwSignal<Option<Aside>>,
}

impl Chat {
    /// For the whole page: a workspace that one leaves does not take the conversation with it.
    pub fn provide() -> Self {
        let (id, view) = asked(&window().location().search().unwrap_or_default());
        let kept = storage().and_then(|it| it.get_item(WIDTH_KEPT_AT).ok()?);
        let width = kept
            .and_then(|it| it.parse::<f64>().ok())
            .unwrap_or(WIDTHS.2);
        let chat = Self {
            view: RwSignal::new(view),
            id: RwSignal::new(id),
            width: RwSignal::new(width.clamp(WIDTHS.0, WIDTHS.1)),
            lists: RwSignal::new(false),
            scope: RwSignal::new(String::new()),
            sought: RwSignal::new(None),
            wants: RwSignal::new(engine::Wants::default()),
            writes: Trigger::new(),
            given: RwSignal::new(None),
            carried: RwSignal::new(None),
            over: RwSignal::new(false),
            asks_about: RwSignal::new(None),
            asked: RwSignal::new(None),
            aside: RwSignal::new(None),
        };
        provide_context(chat);
        chat
    }

    pub fn using() -> Self {
        expect_context()
    }

    fn shows(&self, id: Option<Uuid>) {
        if self.id.get_untracked() != id {
            self.id.set(id);
        }
        self.lists.set(false);
        if self.view.get_untracked() == View::Closed {
            self.view.set(View::Beside);
        }
    }

    pub fn opens(&self, id: Uuid) {
        self.shows(Some(id));
    }

    /// On a message of it.
    fn opens_at(&self, id: Uuid, to: heard::Sought) {
        self.sought.set(Some((id, to)));
        self.shows(Some(id));
    }

    pub fn begins(&self) {
        self.shows(None);
    }

    /// Asks something from a page, about nothing in particular: a conversation begins with it.
    pub fn asks(&self, said: String) {
        self.begins();
        self.asked.set(Some(from_here::Question {
            said,
            about: None,
            anchor: None,
            project: None,
        }));
    }

    fn shows_aside(&self, which: Aside) {
        self.aside
            .update(|it| *it = (*it != Some(which)).then_some(which));
    }

    /// It is over the conversation: one that goes to another one wants to read that one.
    fn leaves_narrow_aside(&self) {
        let wide = window().inner_width().ok().and_then(|it| it.as_f64());
        let has_room = wide.is_some_and(|it| it >= ROOM_FOR_ASIDE);
        if self.view.get_untracked() != View::Whole || !has_room {
            self.aside.set(None);
        }
    }

    fn is_new(&self) -> bool {
        self.id.read().is_none()
    }
}

/// What the chat hears of the page that it is beside, for as long as one looks at a workspace.
pub fn listens_to_the_page(chat: Chat, here: crate::shell::Here) {
    given::listens(chat, here);
    given::in_every_menu(chat, here);
    from_here::opens_with_a_key(chat, here);
}

/// What this browser keeps for whoever uses it. None: it refuses.
fn storage() -> Option<web_sys::Storage> {
    window().local_storage().ok().flatten()
}
