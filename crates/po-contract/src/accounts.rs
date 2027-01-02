//! Signing in: what the first screen shows, and who somebody is.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// How one signs in here. It names nobody.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignInWays {
    /// False: one person uses this server, and does not sign in.
    pub auth_required: bool,
    pub providers: Vec<SignInWay>,
    pub allow_registration: bool,
    /// False: nobody can decide for everybody yet, and the screens say how to name somebody.
    pub has_deciding_account: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SignInWay {
    Password {
        id: String,
        name: String,
    },
    Oidc {
        id: String,
        name: String,
        /// The desktop application comes back by itself.
        native: bool,
        /// The desktop application needs the HTTP server to come back on.
        needs_http: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        native_scheme: Option<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Credentials {
    pub email: String,
    pub password: String,
}

/// What the screens know of somebody.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Account {
    pub id: Uuid,
    pub email: String,
    pub name: String,
    pub picture_url: Option<String>,
    /// Decides for everybody on this server.
    pub is_root: bool,
}

/// Somebody has just signed in. The cookie that renews the token comes with the answer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignedIn {
    pub token: String,
    pub user: Account,
}

/// Another token, for the cookie.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Renewed {
    pub token: String,
}

/// What opens a WebSocket once.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocketTicket {
    pub ticket: String,
}
