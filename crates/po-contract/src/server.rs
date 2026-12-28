//! What the server says of itself to somebody who is signed in.

use serde::{Deserialize, Serialize};

/// `GET /api/server/addresses`: where a phone, or another computer, finds this server.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Addresses {
    /// The one that its configuration gives it (`server.public_url`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_url: Option<String>,
    /// Whether it answers others than this computer.
    pub is_open: bool,
    /// Those of its network, the one that lasts first. None when it is not open.
    pub nearby: Vec<String>,
}
