//! Why an engine did not do what it was asked, in words that somebody can act on, and what there is to do.

use po_contract::engines::{Engine, Fault};

use crate::tr;

/// What it is called. None: these screens do not know it, and what the server says of it is all that there is.
pub fn title(code: &str) -> Option<String> {
    Some(match code {
        "no_provider" => tr!("providerErrors.titles.no_provider"),
        "endpoint_not_allowed" => tr!("providerErrors.titles.endpoint_not_allowed"),
        "instance_not_found" => tr!("providerErrors.titles.instance_not_found"),
        "provider_conflict" => tr!("providerErrors.titles.provider_conflict"),
        "cli_not_found" => tr!("providerErrors.titles.cli_not_found"),
        "provider_error" => tr!("providerErrors.titles.provider_error"),
        "provider_unknown" => tr!("providerErrors.titles.provider_unknown"),
        "provider_unavailable" => tr!("providerErrors.titles.provider_unavailable"),
        "auth_required" => tr!("providerErrors.titles.auth_required"),
        "credentials_locked" => tr!("providerErrors.titles.credentials_locked"),
        "unauthorized" => tr!("providerErrors.titles.unauthorized"),
        "endpoint_unreachable" => tr!("providerErrors.titles.endpoint_unreachable"),
        "model_no_tools" => tr!("providerErrors.titles.model_no_tools"),
        "context_too_small" => tr!("providerErrors.titles.context_too_small"),
        "rate_limited" => tr!("providerErrors.titles.rate_limited"),
        "overloaded" => tr!("providerErrors.titles.overloaded"),
        "timeout" => tr!("providerErrors.titles.timeout"),
        "process_exited" => tr!("providerErrors.titles.process_exited"),
        "protocol" => tr!("providerErrors.titles.protocol"),
        "unsupported" => tr!("providerErrors.titles.unsupported"),
        "turn_in_progress" => tr!("providerErrors.titles.turn_in_progress"),
        "invalid_request" => tr!("providerErrors.titles.invalid_request"),
        "closed" => tr!("providerErrors.titles.closed"),
        "security_gate_closed" => tr!("providerErrors.titles.security_gate_closed"),
        "origin_mismatch" => tr!("providerErrors.titles.origin_mismatch"),
        "endpoint_invalid_url" => tr!("providerErrors.titles.endpoint_invalid_url"),
        "endpoint_scheme_not_allowed" => tr!("providerErrors.titles.endpoint_scheme_not_allowed"),
        "endpoint_http_outside_loopback" => {
            tr!("providerErrors.titles.endpoint_http_outside_loopback")
        }
        "endpoint_credentials_in_url" => tr!("providerErrors.titles.endpoint_credentials_in_url"),
        "endpoint_host_missing" => tr!("providerErrors.titles.endpoint_host_missing"),
        "endpoint_private_address" => tr!("providerErrors.titles.endpoint_private_address"),
        "endpoint_unresolvable" => tr!("providerErrors.titles.endpoint_unresolvable"),
        "endpoint_redirects_not_allowed" => {
            tr!("providerErrors.titles.endpoint_redirects_not_allowed")
        }
        "tool_not_in_profile" => tr!("providerErrors.titles.tool_not_in_profile"),
        "engine_unavailable" => tr!("providerErrors.titles.engine_unavailable"),
        "provider_not_chosen" => tr!("providerErrors.titles.provider_not_chosen"),
        "mirror_read_only" => tr!("providerErrors.titles.mirror_read_only"),
        _ => return None,
    })
}

/// Those that say the same whatever happened.
fn plain(code: &str) -> Option<String> {
    Some(match code {
        "no_provider" => tr!("providerErrors.explain.no_provider"),
        "instance_not_found" => tr!("providerErrors.explain.instance_not_found"),
        "provider_conflict" => tr!("providerErrors.explain.provider_conflict"),
        "provider_error" => tr!("providerErrors.explain.provider_error"),
        "provider_unknown" => tr!("providerErrors.explain.provider_unknown"),
        "provider_unavailable" => tr!("providerErrors.explain.provider_unavailable"),
        "unauthorized" => tr!("providerErrors.explain.unauthorized"),
        "endpoint_unreachable" => tr!("providerErrors.explain.endpoint_unreachable"),
        "overloaded" => tr!("providerErrors.explain.overloaded"),
        "timeout" => tr!("providerErrors.explain.timeout"),
        "process_exited" => tr!("providerErrors.explain.process_exited"),
        "protocol" => tr!("providerErrors.explain.protocol"),
        "turn_in_progress" => tr!("providerErrors.explain.turn_in_progress"),
        "invalid_request" => tr!("providerErrors.explain.invalid_request"),
        "closed" => tr!("providerErrors.explain.closed"),
        "security_gate_closed" => tr!("providerErrors.explain.security_gate_closed"),
        "origin_mismatch" => tr!("providerErrors.explain.origin_mismatch"),
        "endpoint_invalid_url" => tr!("providerErrors.explain.endpoint_invalid_url"),
        "endpoint_scheme_not_allowed" => tr!("providerErrors.explain.endpoint_scheme_not_allowed"),
        "endpoint_http_outside_loopback" => {
            tr!("providerErrors.explain.endpoint_http_outside_loopback")
        }
        "endpoint_credentials_in_url" => tr!("providerErrors.explain.endpoint_credentials_in_url"),
        "endpoint_host_missing" => tr!("providerErrors.explain.endpoint_host_missing"),
        "endpoint_private_address" => tr!("providerErrors.explain.endpoint_private_address"),
        "endpoint_unresolvable" => tr!("providerErrors.explain.endpoint_unresolvable"),
        "endpoint_redirects_not_allowed" => {
            tr!("providerErrors.explain.endpoint_redirects_not_allowed")
        }
        "tool_not_in_profile" => tr!("providerErrors.explain.tool_not_in_profile"),
        "engine_unavailable" => tr!("providerErrors.explain.engine_unavailable"),
        "provider_not_chosen" => tr!("providerErrors.explain.provider_not_chosen"),
        "mirror_read_only" => tr!("providerErrors.explain.mirror_read_only"),
        _ => return None,
    })
}

/// It is known: a refusal that is not has only its sentence, and one of those that has no code begins with it.
pub fn known(mut it: Fault) -> Option<Fault> {
    if title(&it.code).is_none()
        && let Some((code, says)) = it.message.split_once(':')
        && title(code).is_some()
    {
        (it.code, it.message) = (code.to_string(), says.trim().to_string());
    }
    title(&it.code).is_some().then_some(it)
}

/// Why it asks who one is, and so what there is to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fix {
    /// Its key is in the safe, and cannot be read.
    Safe,
    /// Its key is in a variable of the server.
    Variable(String),
    /// Somebody has to type this somewhere else.
    Command(String),
    Unknown,
}

pub fn fix(it: &Fault, engine: Option<&Engine>) -> Fix {
    let hint = it.action.as_deref().map(str::trim).unwrap_or_default();
    if hint.is_empty() {
        // One that is only an address has no program to sign in to. That of another machine may have one: it is not guessed.
        let is_an_address = |it: &&Engine| {
            matches!(it.kind.as_str(), "openai_compatible" | "anthropic")
                && it.credential.starts_with("vault:")
        };
        return engine
            .filter(is_an_address)
            .map_or(Fix::Unknown, |_| Fix::Safe);
    }
    if hint.starts_with("store the provider key in the vault") {
        return Fix::Safe;
    }
    let variable = hint.strip_prefix("set the environment variable ");
    match variable.and_then(|it| it.strip_suffix(" on the server")) {
        Some(name) if !name.contains(' ') => Fix::Variable(name.to_string()),
        _ => Fix::Command(hint.to_string()),
    }
}

/// Its machine does not let the tools run without asking: another mode is enough.
pub fn is_about_trust(it: &Fault) -> bool {
    let says = || it.message.to_lowercase().contains("sandbox");
    it.code == "unsupported" && (it.capability.as_deref() == Some("sandbox") || says())
}

pub fn named(it: &Fault, engine: Option<&Engine>) -> String {
    let scope = it.consent_scope.as_deref();
    match (it.code.as_str(), scope) {
        _ if is_about_trust(it) => tr!("siteChat.providerState.rockRefused"),
        ("auth_required", _) => match fix(it, engine) {
            Fix::Safe => tr!("providerErrors.titles.vaultKeyAccess"),
            Fix::Variable(_) => tr!("providerAdmin.common.status.keyMissing"),
            Fix::Unknown => tr!("providerErrors.titles.checkAccess"),
            Fix::Command(_) => tr!("providerErrors.titles.auth_required"),
        },
        ("endpoint_not_allowed", None) => tr!("providerErrors.titles.endpointRefused"),
        ("endpoint_not_allowed", Some("no_project")) => {
            tr!("providerErrors.titles.endpointNotAllowedNoProject")
        }
        (code, _) => title(code).unwrap_or_else(|| tr!("siteChat.resultError.title")),
    }
}

/// `12 s`, `2 min`: how long one is asked to wait.
fn delay(ms: u64) -> String {
    match ms.div_ceil(1_000).max(1) {
        seconds @ ..90 => tr!("providerErrors.delay.seconds", n = seconds),
        seconds => tr!("providerErrors.delay.minutes", n = seconds.div_ceil(60)),
    }
}

/// What happened and what to do, in a sentence or two.
pub fn explains(it: &Fault, project: Option<&str>, engine: Option<&Engine>) -> Option<String> {
    let origin = engine.and_then(|it| it.endpoint_origin.as_deref());
    let there = || match origin {
        Some(origin) => tr!("providerErrors.explain.toOrigin", origin = origin),
        None => tr!("providerErrors.explain.toThis"),
    };
    Some(match it.code.as_str() {
        "endpoint_not_allowed" => match it.consent_scope.as_deref() {
            None => tr!("providerErrors.explain.endpointRefused"),
            Some("no_project") => {
                tr!("providerErrors.explain.endpointNotAllowedNoProject", where = there())
            }
            Some(_) => {
                let who = match project {
                    Some(slug) => tr!("providerErrors.explain.whoProject", project = slug),
                    None => tr!("providerErrors.explain.whoThis"),
                };
                tr!("providerErrors.explain.endpoint_not_allowed", who = who, where = there())
            }
        },
        "model_no_tools" => {
            let subject = match &it.model {
                Some(model) => tr!("providerErrors.explain.modelNamed", model = model),
                None => tr!("providerErrors.explain.modelThis"),
            };
            tr!("providerErrors.explain.model_no_tools", subject = subject)
        }
        "context_too_small" => {
            let sizes = match (it.needed, it.available) {
                (Some(needed), Some(available)) => tr!(
                    "providerErrors.explain.sizesBoth",
                    needed = needed,
                    available = available
                ),
                (Some(needed), None) => tr!("providerErrors.explain.sizesNeeded", needed = needed),
                (None, Some(available)) => {
                    tr!(
                        "providerErrors.explain.sizesAvailable",
                        available = available
                    )
                }
                _ => return Some(tr!("providerErrors.explain.context_too_small_plain")),
            };
            tr!("providerErrors.explain.context_too_small", sizes = sizes)
        }
        "cli_not_found" => match &it.program {
            Some(program) => tr!("providerErrors.explain.cli_not_found", program = program),
            None => tr!("providerErrors.explain.cli_not_found_generic"),
        },
        "rate_limited" => match it.retry_after_ms {
            Some(ms) => tr!("providerErrors.explain.rate_limited_in", delay = delay(ms)),
            None => tr!("providerErrors.explain.rate_limited"),
        },
        "unsupported" => match &it.capability {
            _ if is_about_trust(it) => tr!("providerErrors.sandboxTrustRefused"),
            Some(what) => tr!(
                "providerErrors.explain.unsupported_capability",
                capability = what
            ),
            None => tr!("providerErrors.explain.unsupported"),
        },
        // PO was refused, and not one engine: it says which ones it could have taken.
        "credentials_locked" => match it.fallbacks.as_deref() {
            None => tr!("providerErrors.explain.credentials_locked"),
            Some([]) => tr!("providerErrors.explain.credentialsLockedAuto"),
            Some(_) => tr!("providerErrors.explain.credentialsLockedAutoFallbacks"),
        },
        "auth_required" => match fix(it, engine) {
            Fix::Safe => tr!("providerErrors.explain.auth_required_vault"),
            Fix::Variable(name) => tr!("providerErrors.explain.auth_required_env", variable = name),
            Fix::Command(_) => tr!("providerErrors.explain.auth_required"),
            Fix::Unknown => return None,
        },
        code => return plain(code),
    })
}

/// The same thing can be asked again, and may be answered: nothing has to be changed first.
pub fn can_be_asked_again(it: &Fault) -> bool {
    const FIRST: [&str; 5] = [
        "auth_required",
        "credentials_locked",
        "instance_not_found",
        "engine_unavailable",
        "no_provider",
    ];
    it.code == "endpoint_unreachable"
        || (it.retryable == Some(true) && !FIRST.contains(&it.code.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fault(code: &str) -> Fault {
        Fault {
            code: code.into(),
            ..Fault::default()
        }
    }

    #[test]
    fn a_refusal_is_known_by_its_code_wherever_it_is_said() {
        assert_eq!(known(fault("rate_limited")).unwrap().code, "rate_limited");
        let said = Fault {
            message: "tool_not_in_profile: this session may not call it".into(),
            ..Fault::default()
        };
        let said = known(said).unwrap();
        assert_eq!(
            (said.code.as_str(), said.message.as_str()),
            ("tool_not_in_profile", "this session may not call it")
        );
        let other = Fault {
            message: "note: it is not one".into(),
            ..fault("refs_invalid")
        };
        assert_eq!(known(other), None);
    }

    #[test]
    fn who_asks_who_one_is_says_what_to_do_and_nothing_is_guessed() {
        let of = |hint: &str| {
            let action = Some(hint.to_string());
            let it = Fault {
                action,
                ..fault("auth_required")
            };
            fix(&it, None)
        };
        assert_eq!(of("claude login"), Fix::Command("claude login".into()));
        assert_eq!(
            of("set the environment variable OPENAI_KEY on the server"),
            Fix::Variable("OPENAI_KEY".into())
        );
        assert_eq!(
            of("store the provider key in the vault and grant it"),
            Fix::Safe
        );
        assert_eq!(of("  "), Fix::Unknown);
        assert_eq!(explains(&fault("auth_required"), None, None), None);
    }

    #[test]
    fn what_can_be_asked_again_is_what_needs_nothing_first() {
        let again = |code: &str| {
            can_be_asked_again(&Fault {
                retryable: Some(true),
                ..fault(code)
            })
        };
        assert!(again("overloaded") && !again("credentials_locked"));
        assert!(can_be_asked_again(&fault("endpoint_unreachable")));
        assert!(!can_be_asked_again(&fault("overloaded")));
        assert_eq!(delay(1), tr!("providerErrors.delay.seconds", n = 1));
        assert_eq!(delay(90_001), tr!("providerErrors.delay.minutes", n = 2));
    }
}
