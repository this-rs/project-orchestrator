//! Signing in with an account that the person has elsewhere: Google, Microsoft, Okta, Keycloak and the like (OpenID
//! Connect, by an authorization code).
//!
//! Where the provider is asked comes from the settings, or from its discovery document, read when somebody first signs in
//! and then kept. The server starts without waiting for it, and one that was away is asked again.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;
use tokio::sync::OnceCell;
use url::Url;

use super::native_login::{
    native_redirect_of, Begun, NativeLoginError, NativeLoginStore, NATIVE_PROFILE_ID,
};
use crate::{AuthConfig, OidcConfig};

/// What belongs to one sign-in, and that the settings cannot say for all of them.
const RESERVED: [&str; 3] = ["state", "code_challenge", "code_challenge_method"];

/// What Google is asked, unless the settings say otherwise.
const OF_GOOGLE: [(&str, &str); 2] = [("access_type", "offline"), ("prompt", "consent")];

/// For each request: coming back asks two of them, while a person waits.
const TO_ANSWER: Duration = Duration::from_secs(8);

/// Why a provider lets nobody in. What it says itself is for the logs ([`Refused::why`]), not for whoever signs in.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum Refused {
    /// The same sign-in may work later.
    #[error("{provider} does not answer")]
    Away { provider: String, why: String },
    /// Used already, too old, or not for this server.
    #[error("OIDC code exchange failed")]
    Code { why: String },
    /// An address gives access here, and can be the one that decides for everybody: whoever only typed it is not let in.
    #[error("{provider} says that this address is not verified")]
    Unverified { provider: String },
}

impl Refused {
    pub fn why(&self) -> String {
        match self {
            Self::Away { why, .. } | Self::Code { why } => format!("{self}: {why}"),
            Self::Unverified { .. } => self.to_string(),
        }
    }
}

/// Who signed in, as the provider knows them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OidcUserInfo {
    /// Theirs at the provider, whatever becomes of their address.
    pub external_id: String,
    pub email: String,
    pub name: String,
    pub picture: Option<String>,
}

/// What a provider says of somebody. Each has its own words for their name: Cognito says `username`, others
/// `preferred_username`.
#[derive(Debug, Deserialize)]
struct Said {
    sub: String,
    email: Option<String>,
    /// Some say nothing of it; Cognito says it as a text.
    email_verified: Option<Value>,
    name: Option<String>,
    preferred_username: Option<String>,
    username: Option<String>,
    given_name: Option<String>,
    family_name: Option<String>,
    picture: Option<String>,
}

impl Said {
    fn of(self, provider: &str) -> Result<OidcUserInfo, Refused> {
        let no_address = || Refused::Code {
            why: format!("{provider} gives no address"),
        };
        let email = self.email.ok_or_else(no_address)?;
        let not_theirs = self
            .email_verified
            .is_some_and(|said| said == false || said == "false");
        if not_theirs {
            return Err(Refused::Unverified {
                provider: provider.to_string(),
            });
        }
        let both = [self.given_name, self.family_name];
        let both = both.into_iter().flatten().collect::<Vec<_>>().join(" ");
        let name = self
            .name
            .or(self.preferred_username)
            .or(self.username)
            .or((!both.is_empty()).then_some(both))
            .unwrap_or_else(|| email.split('@').next().unwrap_or(&email).to_string());
        Ok(OidcUserInfo {
            external_id: self.sub,
            name,
            email,
            picture: self.picture,
        })
    }
}

/// Where a provider is asked, by the names of its discovery document.
#[derive(Debug, Clone, Deserialize)]
struct Endpoints {
    #[serde(rename = "authorization_endpoint")]
    authorize: String,
    #[serde(rename = "token_endpoint")]
    token: String,
    #[serde(rename = "userinfo_endpoint")]
    userinfo: Option<String>,
}

#[derive(Deserialize)]
struct Given {
    access_token: String,
}

/// The provider that this server signs people in with.
pub struct OidcClient {
    /// `google`, `okta`: from the settings, or drawn from its name.
    pub provider_key: String,
    pub provider_name: String,
    client_id: String,
    client_secret: String,
    /// Where it sends people back, unless they come from another address of this server.
    redirect_uri: String,
    scopes: String,
    /// What is asked besides, for this provider.
    extra: Vec<(String, String)>,
    discovery: Option<String>,
    endpoints: OnceCell<Endpoints>,
    /// From the settings, for a provider whose document says nothing of it.
    userinfo: Option<String>,
    /// The sign-ins that come back to the desktop application, through no port of this machine.
    native_logins: NativeLoginStore,
    http: reqwest::Client,
}

impl OidcClient {
    /// The provider of the settings. The server starts without one that they describe wrongly.
    pub fn of(auth: Option<&AuthConfig>) -> Option<Arc<Self>> {
        let config = auth?.effective_oidc()?;
        let client = Self::new(&config).inspect_err(|e| {
            let provider = &config.provider_name;
            tracing::error!("nobody can sign in with {provider}, as the settings say it: {e:#}");
        });
        client.ok().map(Arc::new)
    }

    /// # Errors
    ///
    /// When the settings say neither where to ask, nor where to learn it.
    pub fn new(config: &OidcConfig) -> anyhow::Result<Self> {
        let given = config.auth_endpoint.clone();
        let given = given.zip(config.token_endpoint.clone());
        let endpoints = match given {
            _ if config.discovery_url.is_some() => OnceCell::new(),
            Some((authorize, token)) => OnceCell::new_with(Some(Endpoints {
                authorize,
                token,
                userinfo: None,
            })),
            None => {
                anyhow::bail!("it takes `discovery_url`, or `auth_endpoint` and `token_endpoint`")
            }
        };
        let named = || key_of(&config.provider_name);
        let provider_key = config.provider_key.clone().unwrap_or_else(named);
        Ok(Self {
            extra: extra(&provider_key, &config.extra_auth_params),
            provider_key,
            provider_name: config.provider_name.clone(),
            client_id: config.client_id.clone(),
            client_secret: config.client_secret.clone(),
            redirect_uri: config.redirect_uri.clone(),
            scopes: config.scopes.clone(),
            discovery: config.discovery_url.clone(),
            endpoints,
            userinfo: config.userinfo_endpoint.clone(),
            native_logins: NativeLoginStore::for_redirect(native_redirect_of(config)),
            http: reqwest::Client::builder()
                .timeout(TO_ANSWER)
                .build()
                .context("the HTTP client of the sign-in")?,
        })
    }

    /// Where it sends people back, when they do not say where they come from.
    pub fn redirect_uri(&self) -> &str {
        &self.redirect_uri
    }

    /// Where somebody signs in, to come back to `redirect` with a code that is good for whoever has the verifier of this
    /// `challenge` (PKCE, RFC 7636), and for nobody else.
    pub async fn sign_in_url(&self, redirect: &str, challenge: &str) -> Result<String, Refused> {
        self.url(redirect, &proven_by(challenge)).await
    }

    async fn url(&self, redirect: &str, own: &[(&str, &str)]) -> Result<String, Refused> {
        let place = &self.endpoints().await?.authorize;
        let url = Url::parse(place);
        let mut url = url.map_err(|e| self.away(format!("its address, {place}: {e}")))?;
        url.query_pairs_mut()
            .append_pair("client_id", &self.client_id)
            .append_pair("redirect_uri", redirect)
            .append_pair("response_type", "code")
            .append_pair("scope", &self.scopes)
            .extend_pairs(&self.extra)
            .extend_pairs(own);
        Ok(url.into())
    }

    /// Who comes back with this code. `redirect` is where they were sent back, as it was asked.
    pub async fn who(
        &self,
        code: &str,
        redirect: &str,
        verifier: &str,
    ) -> Result<OidcUserInfo, Refused> {
        let endpoints = self.endpoints().await?;
        let form = [
            ("code", code),
            ("code_verifier", verifier),
            ("client_id", &self.client_id),
            ("client_secret", &self.client_secret),
            ("redirect_uri", redirect),
            ("grant_type", "authorization_code"),
        ];
        let asked = self.http.post(&endpoints.token).form(&form);
        let given: Given = self.told("token", asked).await?;

        let place = endpoints.userinfo.as_ref().or(self.userinfo.as_ref());
        let place = place.ok_or_else(|| Refused::Code {
            why: "the settings do not say where to ask who it is (`userinfo_endpoint`)".into(),
        })?;
        let asked = self.http.get(place).bearer_auth(&given.access_token);
        let said: Said = self.told("userinfo", asked).await?;
        said.of(&self.provider_name)
    }

    /// Whether the desktop application can sign in through the browser of the machine.
    pub fn native_enabled(&self) -> bool {
        self.native_logins.is_enabled()
    }

    /// Where to sign in from the desktop application, and what this sign-in is known by.
    pub async fn native_begin(&self) -> Result<(Begun, String), NativeLoginError> {
        if self.native_enabled() {
            // One that is away takes none of the places of those that wait.
            self.endpoints().await?;
        }
        let begun = self.native_logins.begin(NATIVE_PROFILE_ID)?;
        let [challenge, method] = proven_by(&begun.code_challenge);
        let own = [("state", begun.state.as_str()), challenge, method];
        let url = self.url(&begun.redirect_uri, &own).await?;
        Ok((begun, url))
    }

    /// Who comes back to the desktop application, by the address that the system handed to it.
    pub async fn native_complete(&self, returned: &str) -> Result<OidcUserInfo, NativeLoginError> {
        self.native_logins.complete(returned, self).await
    }

    async fn endpoints(&self) -> Result<&Endpoints, Refused> {
        let learn = || async {
            let place = self.discovery.as_deref();
            let place = place.ok_or_else(|| self.away("nothing says where it is".into()))?;
            self.told("discovery", self.http.get(place)).await
        };
        // What it answers there says nothing of the person who signs in.
        let learnt = self.endpoints.get_or_try_init(learn).await;
        learnt.map_err(|refused| self.away(refused.why()))
    }

    /// What it answers to one request. A body that cannot be read is told by its size: it can hold who the person is.
    async fn told<T: DeserializeOwned>(
        &self,
        what: &str,
        asked: reqwest::RequestBuilder,
    ) -> Result<T, Refused> {
        let away = |e: reqwest::Error| self.away(format!("{what}: {e}"));
        let answered = asked.send().await.map_err(away)?;
        let status = answered.status();
        let kind = answered.headers().get(reqwest::header::CONTENT_TYPE);
        let kind = kind.and_then(|it| it.to_str().ok()).unwrap_or("unknown");
        let kind = kind.to_string();
        let body = answered.text().await.map_err(away)?;
        if status.is_server_error() {
            return Err(self.away(format!("{what}: {status}")));
        }
        if !status.is_success() {
            let why = format!("{what}: {status}: {body}");
            return Err(Refused::Code { why });
        }
        serde_json::from_str(&body).map_err(|e| {
            tracing::debug!(provider = %self.provider_name, "{what}: {body}");
            let (size, place) = (body.len(), format!("{}:{}", e.line(), e.column()));
            let why = format!("{what}: {size} bytes of {kind} cannot be read at {place}");
            Refused::Code { why }
        })
    }

    fn away(&self, why: String) -> Refused {
        Refused::Away {
            provider: self.provider_name.clone(),
            why,
        }
    }
}

fn proven_by(challenge: &str) -> [(&str, &str); 2] {
    [
        ("code_challenge", challenge),
        ("code_challenge_method", "S256"),
    ]
}

/// `My Okta` is `my-okta`.
fn key_of(name: &str) -> String {
    let words = name.split(|c: char| !c.is_alphanumeric());
    let words: Vec<_> = words.filter(|word| !word.is_empty()).collect();
    words.join("-").to_lowercase()
}

fn extra(provider: &str, asked: &HashMap<String, String>) -> Vec<(String, String)> {
    let reserved = |name: &str| {
        let is = |own: &&str| name.trim().eq_ignore_ascii_case(own);
        RESERVED.iter().any(is)
    };
    for name in asked.keys().filter(|name| reserved(name)) {
        tracing::warn!("`{name}` belongs to each sign-in: what the settings say of it is not read");
    }
    let asked_here = asked.iter().filter(|(name, _)| !reserved(name));
    let mut extra: Vec<_> = asked_here
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    if provider == "google" {
        let unsaid = OF_GOOGLE
            .iter()
            .filter(|(name, _)| !asked.contains_key(*name));
        extra.extend(unsaid.map(|(name, value)| (name.to_string(), value.to_string())));
    }
    extra
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::matchers::path;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn a_provider_without_a_key_has_that_of_its_name() {
        for (name, key) in [
            ("Google", "google"),
            ("  AWS Cognito ", "aws-cognito"),
            ("Auth0", "auth0"),
        ] {
            assert_eq!(key_of(name), key);
        }
    }

    #[test]
    fn each_provider_has_its_own_words_for_the_name_of_somebody() {
        let known = |says: Value| {
            let mut who = json!({"sub": "42", "email": "ada@example.com"});
            let says = says.as_object().unwrap().clone();
            who.as_object_mut().unwrap().extend(says);
            let who: Said = serde_json::from_value(who).unwrap();
            who.of("Okta")
        };
        for (says, name) in [
            (json!({"name": "Ada", "username": "al"}), "Ada"),
            (
                json!({"username": "al", "cognito:username": "x", "email_verified": "true"}),
                "al",
            ),
            (json!({"preferred_username": "al@corp"}), "al@corp"),
            (
                json!({"given_name": "Ada", "family_name": "Lovelace"}),
                "Ada Lovelace",
            ),
            (json!({"family_name": "Lovelace"}), "Lovelace"),
            (json!({}), "ada"),
        ] {
            assert_eq!(known(says).unwrap().name, name);
        }
        let picture = known(json!({"picture": "https://example.com/ada.png"}));
        assert!(picture.unwrap().picture.is_some());
        let unverified = known(json!({"email_verified": false}));
        assert!(matches!(unverified, Err(Refused::Unverified { .. })));
    }

    #[test]
    fn what_google_is_asked_unless_the_settings_say_otherwise() {
        let asked = |provider: &str, settings: &[(&str, &str)]| {
            let settings = settings
                .iter()
                .map(|(name, value)| (name.to_string(), value.to_string()));
            let mut asked = extra(provider, &settings.collect());
            asked.sort();
            let asked = asked.iter().map(|(name, value)| format!("{name}={value}"));
            asked.collect::<Vec<_>>()
        };
        assert_eq!(
            asked("google", &[]),
            ["access_type=offline", "prompt=consent"]
        );
        let ours = [("prompt", "select_account"), (" State", "fixed")];
        assert_eq!(
            asked("google", &ours),
            ["access_type=offline", "prompt=select_account"]
        );
        assert_eq!(asked("okta", &ours), ["prompt=select_account"]);
    }

    /// What somebody is called has no place in the logs.
    #[tokio::test]
    async fn an_answer_that_cannot_be_read_is_told_by_its_size() {
        let provider = MockServer::start().await;
        let given = ResponseTemplate::new(200).set_body_json(json!({"access_token": "theirs"}));
        let token = Mock::given(path("/token")).respond_with(given);
        token.mount(&provider).await;
        let body = r#"{"email": "private@example.com", "name": 271828}"#;
        let who = ResponseTemplate::new(200).set_body_raw(body, "application/json");
        let who = Mock::given(path("/userinfo")).respond_with(who);
        who.mount(&provider).await;

        let config = OidcConfig {
            provider_key: None,
            provider_name: "Okta".into(),
            discovery_url: None,
            auth_endpoint: Some(format!("{}/authorize", provider.uri())),
            token_endpoint: Some(format!("{}/token", provider.uri())),
            userinfo_endpoint: Some(format!("{}/userinfo", provider.uri())),
            client_id: "po".into(),
            client_secret: "secret".into(),
            redirect_uri: "https://po.example.com/auth/callback".into(),
            native_redirect_uri: None,
            scopes: "openid".into(),
            extra_auth_params: HashMap::new(),
        };
        let client = OidcClient::new(&config).unwrap();
        let refused = client.who("good", client.redirect_uri(), "proof").await;
        let why = refused.unwrap_err().why();
        let size = format!("{} bytes of application/json", body.len());
        assert!(why.contains("userinfo") && why.contains(&size), "{why}");
        assert!(!why.contains("private") && !why.contains("271828"), "{why}");

        let nowhere = OidcConfig {
            auth_endpoint: None,
            ..config
        };
        assert!(OidcClient::new(&nowhere).is_err());
    }
}
