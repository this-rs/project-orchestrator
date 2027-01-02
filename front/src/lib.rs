//! The screens of Project Orchestrator, in Leptos.
//!
//! They come one by one, next to the React ones, which stay where they are: these live under [`nav::BASE`], and the entry
//! of a screen that has not come yet opens the React one. Both read the same session and the same server.
//!
//! - What the server says is read with its own types (`po-contract`).
//! - What every this-rs application draws comes from `this-ui`.
//! - Every text is in `texts/`, in thirteen languages. [`tr!`] does not compile with a name that is not there.

pub mod address;
pub mod api;
pub mod app;
pub mod chat;
pub mod live;
pub mod moment;
pub mod nav;
pub mod pages;
pub mod reading;
pub mod safe;
pub mod session;
pub mod shell;
pub mod talk;
pub mod texts;
pub mod ui;
pub mod wire;
