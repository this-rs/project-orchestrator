//! What is asked to the server, and what it refuses.

use gloo_net::http::{Method, RequestBuilder, Response};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{AbortSignal, Blob, FormData, RequestCredentials};

use crate::session;
use crate::tr;

/// Why something could not be had.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The server refused, and said why.
    Refused { status: u16, why: String },
    /// Nobody answered.
    Unreachable,
    /// It went away, and no answer came in time.
    Late,
    /// A page no longer belongs to the result we started reading.
    Inconsistent,
    /// Something else than the server answered: a page of a proxy, or the JSON of another version.
    Unreadable { what: String },
}

impl Failure {
    pub fn is_not_found(&self) -> bool {
        matches!(self, Self::Refused { status: 404, .. })
    }

    /// It is not there, or what the address says of it is no name of a thing.
    pub fn is_not_there(&self) -> bool {
        matches!(
            self,
            Self::Refused {
                status: 400 | 404 | 422,
                ..
            }
        )
    }

    /// The sentence for whoever looks.
    pub fn said(&self) -> String {
        match self {
            Self::Refused { status: 401, .. } => tr!("app.api.sessionExpired"),
            Self::Refused { why, .. } if !why.is_empty() => why.clone(),
            Self::Refused { status, .. } => format!("HTTP {status}"),
            Self::Unreachable | Self::Late | Self::Inconsistent => {
                tr!("auth.bootRefreshFailed.description")
            }
            Self::Unreadable { what } => {
                tr!("app.api.nonJson", request = what, status = "", type = "")
            }
        }
    }
}

pub type Asked<T> = Result<T, Failure>;

/// How long a file has to be sent, and read by the server. A proxy that takes it and never answers would let one wait for
/// ever.
const FILE_MS: u32 = 180_000;

/// How the server says no: `{"error": "…"}`.
#[derive(Deserialize)]
struct Refusal {
    error: String,
}

/// The sentence of a refusal. A page of HTML says nothing that anybody can use.
fn why(body: &str) -> String {
    if let Ok(Refusal { error }) = serde_json::from_str(body) {
        return error;
    }
    let body = body.trim();
    let a_sentence = !body.starts_with('<') && body.len() < 500;
    let body = if a_sentence { body } else { "" };
    body.to_string()
}

/// What a request carries.
enum Body {
    Nothing,
    Json(String),
    /// A file, with what says where it goes.
    Form(FormData),
}

impl Body {
    fn of(with: Option<&impl Serialize>) -> Self {
        match with {
            Some(with) => Self::Json(serde_json::to_string(with).unwrap_or_default()),
            None => Self::Nothing,
        }
    }
}

/// One round trip, as whoever is signed in. A token that is past its time is renewed, once.
async fn ask(method: Method, at: &str, body: Body) -> Asked<Response> {
    ask_at_version(method, at, body, None).await
}

async fn ask_at_version(
    method: Method,
    at: &str,
    body: Body,
    version: Option<u64>,
) -> Asked<Response> {
    let mut answer = send(&method, at, &body, version).await?;
    if answer.status() == 401 {
        match session::renew().await {
            Ok(()) => answer = send(&method, at, &body, version).await?,
            Err(Failure::Refused { .. }) => {}
            // Nobody said that the session is over.
            Err(away) => return Err(away),
        }
    }
    if answer.status() == 401 {
        session::over();
    }
    refused(answer).await
}

async fn send(method: &Method, at: &str, body: &Body, version: Option<u64>) -> Asked<Response> {
    let mut asked = RequestBuilder::new(at)
        .method(method.clone())
        .credentials(RequestCredentials::Include);
    if let Some(token) = session::token() {
        asked = asked.header("Authorization", &format!("Bearer {token}"));
    }
    if let Some(version) = version {
        asked = asked.header("If-Match", &format!(r#""{version}""#));
    }
    let ready = match body {
        Body::Nothing if method == Method::GET => {
            let patience = AbortSignal::timeout_with_u32(60_000);
            asked
                .cache(web_sys::RequestCache::NoStore)
                .abort_signal(Some(&patience))
                .build()
        }
        Body::Nothing => asked.build(),
        Body::Json(body) => {
            let asked = asked.header("Content-Type", "application/json");
            asked.body(body.clone())
        }
        // The browser says what separates the parts.
        Body::Form(form) => {
            let patience = AbortSignal::timeout_with_u32(FILE_MS);
            asked.abort_signal(Some(&patience)).body(form.clone())
        }
    };
    let sent = ready.map_err(|_| Failure::Unreachable)?.send().await;
    sent.map_err(|why| match why {
        gloo_net::Error::JsError(why) if why.name == "TimeoutError" => Failure::Late,
        _ => Failure::Unreachable,
    })
}

async fn refused(answer: Response) -> Asked<Response> {
    if answer.ok() {
        return Ok(answer);
    }
    let (status, body) = (answer.status(), answer.text().await.unwrap_or_default());
    Err(Failure::Refused {
        status,
        why: why(&body),
    })
}

async fn read<T: DeserializeOwned>(answer: Response, at: &str) -> Asked<T> {
    let what = || Failure::Unreadable {
        what: at.split('?').next().unwrap_or(at).to_string(),
    };
    let body = answer.text().await.map_err(|_| Failure::Unreachable)?;
    serde_json::from_str(&body).map_err(|error| {
        leptos::logging::error!("{at}: {error}");
        what()
    })
}

pub async fn get<T: DeserializeOwned>(at: &str) -> Asked<T> {
    read(ask(Method::GET, at, Body::Nothing).await?, at).await
}

/// The bytes of a file. An address alone would not do: a page that the browser opens has no token.
pub async fn file(at: &str) -> Asked<Blob> {
    let answer = ask(Method::GET, at, Body::Nothing).await?;
    let answer: web_sys::Response = answer.into();
    let blob = async { JsFuture::from(answer.blob().ok()?).await.ok() };
    let blob = blob.await.and_then(|blob| blob.dyn_into().ok());
    blob.ok_or(Failure::Unreachable)
}

/// Sends a file, and reads what became of it.
pub async fn send_file<T: DeserializeOwned>(at: &str, form: FormData) -> Asked<T> {
    read(ask(Method::POST, at, Body::Form(form)).await?, at).await
}

/// Changes something: what the server answers besides "done" is not looked at.
pub async fn change(method: Method, at: &str, with: Option<&impl Serialize>) -> Asked<()> {
    ask(method, at, Body::of(with)).await.map(|_| ())
}

/// Writes something, and reads what came of it.
pub async fn write<T: DeserializeOwned>(
    method: Method,
    at: &str,
    with: &impl Serialize,
) -> Asked<T> {
    read(ask(method, at, Body::of(Some(with))).await?, at).await
}

/// Write against a numeric ETag. Renewal keeps the same precondition.
/// A conflict goes back to the caller without retrying the mutation.
pub async fn write_if_match<T: DeserializeOwned>(
    method: Method,
    at: &str,
    with: Option<&impl Serialize>,
    version: u64,
) -> Asked<T> {
    let response = ask_at_version(method, at, Body::of(with), Some(version)).await?;
    read(response, at).await
}

/// The same, for the routes that open a session: with no token, and nothing to renew.
pub(crate) async fn open<T: DeserializeOwned>(
    method: Method,
    at: &str,
    with: Option<&impl Serialize>,
) -> Asked<T> {
    let body = Body::of(with);
    read(refused(send(&method, at, &body, None).await?).await?, at).await
}

/// `path?name=value&…`, without what is not there.
pub fn with_query(path: &str, query: &[(&str, Option<&str>)]) -> String {
    let mut at = String::from(path);
    let mut before = '?';
    for (name, value) in query {
        let Some(value) = value else { continue };
        at.push(before);
        at.push_str(name);
        at.push('=');
        at.push_str(&encoded(value));
        before = '&';
    }
    at
}

/// What an address can carry as it is stays, and the rest goes byte by byte.
pub fn encoded(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            other => out.push_str(&format!("%{other:02X}")),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_query_carries_what_is_there() {
        let query = [
            ("q", Some("é & co")),
            ("project_slug", None),
            ("limit", Some("100")),
        ];
        let at = with_query("/api/decisions/search", &query);
        assert_eq!(at, "/api/decisions/search?q=%C3%A9%20%26%20co&limit=100");
        assert_eq!(with_query("/api/x", &[("a", None)]), "/api/x");
    }

    #[test]
    fn a_refusal_is_a_sentence_or_nothing() {
        assert_eq!(
            why(r#"{"error":"Decision not found"}"#),
            "Decision not found"
        );
        assert_eq!(why("too late"), "too late");
        assert_eq!(why("<html><body>502</body></html>"), "");
    }
}
