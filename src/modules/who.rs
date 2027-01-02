//! Who may ask: some routes answer a person only, and a few of them the one who decides for everybody.
//!
//! `auth::middleware` refuses the token of an agent on most of these paths already; each handler asks again, so that the
//! rule goes with the handler when its path changes.

use uuid::Uuid;

use super::Result;
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::jwt::Claims;

/// Refuses an agent, and says `why`. A server without authentication has one user, and nobody to tell apart.
pub(crate) fn a_person(state: &OrchestratorState, claims: &Claims, why: &str) -> Result<()> {
    if state.auth_config.is_none() || claims.is_human() {
        return Ok(());
    }
    Err(AppError::Forbidden(why.to_string()))
}

/// [`a_person`], for how the engines are set.
pub(crate) fn who_sets(state: &OrchestratorState, claims: &Claims) -> Result<()> {
    let why = "provider settings can only be changed by a signed-in user";
    a_person(state, claims, why)
}

/// What applies to the conversations of others (the pilot of the whole server, the consent for the chats outside any
/// project): the account that decides for everybody only (`auth.root_email`, else `auth.root_account`: see
/// `AuthConfig::is_deciding_account`). Any other person could otherwise send everyone's content to an endpoint of their
/// choosing.
pub(crate) fn who_decides_for_all(state: &OrchestratorState, claims: &Claims) -> Result<()> {
    who_sets(state, claims)?;
    let Some(auth) = state.auth_config.as_ref() else {
        return Ok(());
    };
    let person = Uuid::parse_str(&claims.sub).unwrap_or(Uuid::nil());
    if auth.is_deciding_account(person, claims.email.as_str()) {
        return Ok(());
    }
    // Nobody is named: "ask your administrator" would be a dead end, there is none. The refusal names the setting that
    // makes one (measured 24/11/2026 on an OIDC-only server, where the owner himself was refused).
    let why = match auth.deciding_email() {
        None => {
            "deciding_account_missing: this server names no account that decides for \
             everyone. Set `auth.root_email` to that account in config.yaml, then restart \
             the server; nothing was changed"
        }
        Some(_) => "root_required: only the root account can change this server-wide setting",
    };
    Err(AppError::Forbidden(why.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::jwt::TOKEN_TYPE_AGENT_SESSION;
    use crate::test_helpers::{mock_app_state, server_state_from, test_auth_config};
    use std::sync::Arc;

    /// Each says no by itself: the middleware refuses an agent before it comes to these handlers, and a path that
    /// leaves its list would not be seen.
    #[tokio::test]
    async fn an_agent_is_refused_without_the_middleware() {
        let person = Claims::person(&Uuid::new_v4().to_string(), "me@there.dev", "Somebody");
        let agent = Claims {
            token_type: Some(TOKEN_TYPE_AGENT_SESSION.to_string()),
            ..person.clone()
        };
        let mut state = server_state_from(mock_app_state()).await;
        let mut on = |decides: Option<&str>| {
            let auth = decides.map(|email| crate::AuthConfig {
                root_email: Some(email.to_string()),
                ..test_auth_config()
            });
            Arc::get_mut(&mut state).unwrap().auth_config = auth;
            state.clone()
        };
        let says = |answer: Result<()>| match answer {
            Ok(()) => String::new(),
            Err(AppError::Forbidden(why)) => why.split(':').next().unwrap().to_string(),
            Err(other) => panic!("{other:?}"),
        };
        let nobody_to_tell_apart = on(None);
        for who in [&person, &agent] {
            assert_eq!(says(who_sets(&nobody_to_tell_apart, who)), "");
            assert_eq!(says(who_decides_for_all(&nobody_to_tell_apart, who)), "");
        }
        drop(nobody_to_tell_apart);
        let somebody_else = on(Some("another@there.dev"));
        let not_an_agent = "provider settings can only be changed by a signed-in user";
        assert_eq!(says(who_sets(&somebody_else, &person)), "");
        assert_eq!(says(who_sets(&somebody_else, &agent)), not_an_agent);
        let decides = |who| says(who_decides_for_all(&somebody_else, who));
        assert_eq!(decides(&person), "root_required");
        assert_eq!(decides(&agent), not_an_agent);
        drop(somebody_else);
        let them = on(Some(&person.email));
        assert_eq!(says(who_decides_for_all(&them, &person)), "");
        assert_eq!(says(who_decides_for_all(&them, &agent)), not_an_agent);
    }
}
