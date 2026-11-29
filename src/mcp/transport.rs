//! Transport abstraction for MCP tool dispatch.
//!
//! Two implementations exist:
//! - [`crate::mcp::http_client::McpHttpClient`] — HTTP to the REST API, for
//!   external MCP clients when the server is explicitly enabled.
//! - [`crate::mcp::router_client::RouterClient`] — in-process dispatch to the
//!   axum router via `tower::ServiceExt::oneshot`, for native desktop mode
//!   without any HTTP listener.
//!
//! Both preserve the same identity and scope protections: the bearer token is
//! injected on every request, so `require_auth` → `AuthUser`, `tool_profile`,
//! audit and quotas apply identically regardless of the transport.

use crate::auth::tool_profile::ToolProfile;
use anyhow::Result;
use async_trait::async_trait;
use serde_json::Value;

/// The tool profile a transport carrying an optional session token grants.
///
/// Mirrors the resolution order of `McpHttpClient::tool_profile` so the two
/// transports agree on what a token means: the read-only environment flag wins,
/// then the signed token, then the full profile when there is no token.
pub fn tool_profile_from_token(auth_token: Option<&str>) -> ToolProfile {
    use crate::auth::tool_profile::{ToolProfile, READ_ONLY, TOOL_PROFILE_ENV};
    if std::env::var(TOOL_PROFILE_ENV).is_ok_and(|v| v == READ_ONLY) {
        return ToolProfile::ReadOnly;
    }
    match auth_token {
        Some(token) => ToolProfile::from_unverified_token(token),
        None => ToolProfile::Full,
    }
}

/// How a [`super::handlers::ToolHandler`] reaches the orchestrator.
#[async_trait]
pub trait ToolTransport: Send + Sync {
    async fn get(&self, path: &str) -> Result<Value>;
    async fn get_with_query(&self, path: &str, query: &[(String, String)]) -> Result<Value>;
    async fn post(&self, path: &str, body: &Value) -> Result<Value>;
    async fn put(&self, path: &str, body: &Value) -> Result<Value>;
    async fn patch(&self, path: &str, body: &Value) -> Result<Value>;
    async fn delete(&self, path: &str) -> Result<Value>;
    async fn delete_with_body(&self, path: &str, body: &Value) -> Result<Value>;
    async fn send_if_match(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
        if_match: Option<u64>,
    ) -> Result<Value>;
    async fn vault_call(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value>;
    fn tool_profile(&self) -> ToolProfile;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::jwt::{generate_session_token, AgentSessionBinding, Claims};
    use crate::auth::tool_profile::{READ_ONLY, RESTRICTED, TOOL_PROFILE_ENV};
    use crate::mcp::http_client::McpHttpClient;

    #[test]
    fn http_and_token_helper_agree_on_the_tool_profile() {
        const CHILD: &str = "PO_TEST_MCP_PROFILE_CHILD";
        if let Ok(mode) = std::env::var(CHILD) {
            let binding = AgentSessionBinding {
                session_id: "test-session".into(),
                ceiling: None,
                tool_profile: Some(RESTRICTED.into()),
                third_party: false,
            };
            let token = generate_session_token(
                &Claims::anonymous(),
                Some(&binding),
                "test-only-signing-key-for-mcp-profiles",
                60,
            )
            .unwrap()
            .0;
            let (anonymous, signed) = if mode == READ_ONLY {
                (ToolProfile::ReadOnly, ToolProfile::ReadOnly)
            } else {
                (ToolProfile::Full, ToolProfile::Restricted)
            };
            for (token, expected) in [(None, anonymous), (Some(token), signed)] {
                assert_eq!(tool_profile_from_token(token.as_deref()), expected);
                let client = McpHttpClient::new("http://127.0.0.1:1".into(), token);
                assert_eq!(ToolTransport::tool_profile(&client), expected);
            }
            return;
        }

        // Override the profile in a separate process to keep parallel tests isolated.
        for mode in ["unconfigured", READ_ONLY] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args([
                "--exact",
                "mcp::transport::tests::http_and_token_helper_agree_on_the_tool_profile",
            ]);
            child.env(CHILD, mode).env_remove(TOOL_PROFILE_ENV);
            if mode == READ_ONLY {
                child.env(TOOL_PROFILE_ENV, READ_ONLY);
            }
            let result = child.output().unwrap();
            let output = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && output.contains("1 passed"),
                "profile check for {mode}: {output}"
            );
        }
    }
}
