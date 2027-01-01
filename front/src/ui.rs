//! The blocks that every screen is made of: a page, its rows, its menus, its sheets.
//!
//! Buttons, fields, sheets and notices are those of `this-ui` (`.vw-…`), with the colours of PO (`styles/po.css`). What is
//! here is what a list of PO needs besides (`.po-…`).

mod board;
mod copy;
mod dates;
mod figure;
mod filters;
mod gauge;
mod icon;
mod listing;
mod menu;
mod more;
mod notices;
mod page;
mod prose;
mod row;
mod scene;
mod selection;
mod sheet;
mod size;
mod status;
mod switch;
pub mod things;
pub mod words;

pub use board::{ListOrBoard, OnBoard, board, on_the_board};
pub use copy::{copied, kept_as, saved};
pub use dates::{RelativeTime, provide_time};
pub use figure::{Diagram, Figures, Wide as WideFigure};
pub use filters::{Choice, FilterBar, Search, Select};
pub use gauge::{Gauge, Gauges, Ring, percent};
pub use icon::icon;
pub use listing::Listing;
pub use menu::{Action, Confirm, Menu, MenuItem, OnceSure, Opens, RowMenu, WithAnything, unique};
pub use more::More;
pub use notices::{NoticeHost, Notices, provide_notices, use_notices};
pub use page::{
    Empty, Explained, Fact, Facts, HowItWorks, ListGroup, Page, RowsToCome, Section, TryAgain,
    named,
};
pub use prose::{Prose, Rewrites, Written};
pub use row::{Each, Row, Rows};
pub use scene::{CodeFromAbove, Made};
pub use selection::{RemoveAll, Selection, Tick, TickedBar};
pub use sheet::{Field, Form, Sheet, TextArea};
pub use size::{size, span};
pub use status::{Priority, Status, StatusChoice, Tone, shown, stands};
pub use switch::{Switch, Switches};
