//! The chat. It is beside every page, or over it when one wants all the room: no page holds it.
//!
//! Which conversation is there, and how it is seen, stays in the address of whatever page is under it
//! (`?chat=…&chatView=…`): a reload finds it again, and so does somebody whom one sends the address to. The names are those
//! of the React screens, so that one passes from the ones to the others with the same conversation.

mod address;
mod around;
mod asks;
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
mod head;
mod heard;
mod held;
mod list;
mod look;
mod namer;
mod panel;
mod permit;
mod piece;
mod rename;
mod row;
mod said;
mod scope;
mod stops;
mod tool;
mod trouble;
mod welcome;

use leptos::prelude::*;
use uuid::Uuid;

use crate::tr;
use po_contract::conversations::ConversationSeen;

pub use address::{asked, with};
pub use draft::forget_all as forget_drafts;
pub use list::List;
pub use panel::{Panel, Toggle, opens_what_is_pressed};

const SESSIONS: &str = "/api/chat/sessions";

fn at(id: Uuid) -> String {
    format!("{SESSIONS}/{id}")
}

/// What it is called: by what it began with when nobody named it.
fn title(it: &ConversationSeen) -> String {
    let named = it.session.title.clone();
    let named = named.filter(|it| !it.trim().is_empty());
    named.unwrap_or_else(|| {
        let id = it.session.id.to_string();
        tr!("siteRest.sessions.untitled", id = &id[..8])
    })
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

    fn is_new(&self) -> bool {
        self.id.read().is_none()
    }
}

/// What this browser keeps for whoever uses it. None: it refuses.
fn storage() -> Option<web_sys::Storage> {
    window().local_storage().ok().flatten()
}
