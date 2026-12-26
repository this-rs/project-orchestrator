//! The blocks that every screen is made of: a page, its rows, its menus, its sheets.
//!
//! Buttons, fields, sheets and notices are those of `this-ui` (`.vw-…`), with the colours of PO (`styles/po.css`). What is
//! here is what a list of PO needs besides (`.po-…`).

mod dates;
mod filters;
mod icon;
mod menu;
mod notices;
mod page;
mod prose;
mod row;
mod sheet;
mod status;
pub mod words;

pub use dates::RelativeTime;
pub use filters::{Choice, FilterBar, Search, Select};
pub use icon::icon;
pub use menu::{Action, Confirm, Menu, MenuItem, RowMenu};
pub use notices::{NoticeHost, Notices, provide_notices, use_notices};
pub use page::{
    Empty, Explained, Fact, Facts, ListGroup, Page, RowsToCome, Section, TryAgain, named,
};
pub use prose::Prose;
pub use row::{Row, Rows};
pub use sheet::{Field, Sheet, TextArea};
pub use status::{Status, StatusChoice, Tone};
