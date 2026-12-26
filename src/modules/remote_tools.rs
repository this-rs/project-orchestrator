//! The tools of this server, for a program that is elsewhere: claude.ai, or Claude Code on another machine.
//!
//! - `consent`: a program asks a person, over OAuth 2.1. `/.well-known/oauth-authorization-server`,
//!   `/.well-known/oauth-protected-resource`, `POST /oauth/register`, `/oauth/authorize`, `POST /oauth/token`
//! - `tools`: it calls them, over the "Streamable HTTP" of MCP. `POST /mcp`, `DELETE /mcp`
//!
//! Nothing of this is there unless `remote_mcp.enabled`: a server says nothing of it by itself.

use axum::routing::{get, post};
use axum::Router;

use super::{Domain, Entity};
use crate::api::handlers::OrchestratorState;

mod consent;
mod tools;

pub(crate) use consent::says_where_to_ask;

/// To whoever asks: a program has no token yet.
pub(super) fn open_domain(state: &OrchestratorState) -> Domain {
    let entities = match state.remote_mcp.enabled {
        true => bounded_public_routes(state),
        false => Vec::new(),
    };
    Domain {
        name: "remote_access",
        entities,
    }
}

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    let entities = match state.remote_mcp.enabled {
        true => protected_routes(state),
        false => Vec::new(),
    };
    Domain {
        name: "remote_tools",
        entities,
    }
}

fn bounded_public_routes(state: &OrchestratorState) -> Vec<Entity> {
    let consent = Router::new()
        .route(
            "/.well-known/oauth-authorization-server",
            get(consent::who_gives),
        )
        .route(
            "/.well-known/oauth-protected-resource",
            get(consent::what_is_given),
        )
        .route("/oauth/register", post(consent::register))
        .route(
            "/oauth/authorize",
            get(consent::ask).post(consent::answered),
        )
        .route("/oauth/token", post(consent::give))
        .with_state(state.clone());
    vec![Entity::new("tool_consent", "tool_consents", consent)]
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let tools = Router::new()
        .route(
            "/mcp",
            post(tools::call)
                .get(tools::nothing_to_say)
                .delete(tools::end),
        )
        .with_state(tools::Remote::new(state));
    vec![Entity::new("remote_tool", "remote_tools", tools)]
}
