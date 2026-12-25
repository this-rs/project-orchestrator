//! Authentication module — OIDC, password auth, JWT
//!
//! Provides:
//! - JWT token encoding/decoding (`jwt` submodule)
//! - Generic OIDC client (`oidc` submodule) — works with Google, Microsoft, Okta, etc.
//! - Axum middleware for route protection (`middleware` submodule)
//! - AuthUser extractor for handlers (`extractor` submodule)
#[allow(unused_imports)]
use crate::neo4j::traits::*;

pub mod agent_tokens;
pub mod extractor;
pub mod jwt;
pub mod jwt_crypto;
pub mod middleware;
pub mod native_login;
pub mod oauth_server;
pub mod oidc;
pub mod refresh;
pub mod renewal;
pub mod session;
#[cfg(test)]
mod third_party_tests;
pub mod token_file;
pub mod tool_profile;
