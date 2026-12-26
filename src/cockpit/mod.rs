//! The cockpit: what asks for somebody, who works, and what runs. It is read from the store and from what the server
//! holds in memory, apart from the requests, which `src/modules/cockpit.rs` serves.

pub mod activity;
pub mod agents;
pub mod aggregate;
pub mod alerts;
pub mod attention;
