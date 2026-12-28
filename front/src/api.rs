//! What is asked to the server, and what it refuses.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use gloo_net::http::{Method, RequestBuilder, Response};
use js_sys::Promise;
use po_contract::engines::Fault;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{AbortSignal, Blob, FormData, ProgressEvent, RequestCredentials, XmlHttpRequest};

use crate::session;
use crate::talk::fault::known;
use crate::tr;

/// Why something could not be had.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The server refused, and said why; and what an engine ran into, when it is what it is about.
    Refused {
        status: u16,
        why: String,
        fault: Option<Box<Fault>>,
    },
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

impl Failure {
    /// What an engine ran into: there is something to do about it.
    pub fn fault(&self) -> Option<Fault> {
        match self {
            Self::Refused { fault, .. } => fault.as_deref().cloned(),
            _ => None,
        }
    }

    fn refused(status: u16, body: &str) -> Self {
        let fault = serde_json::from_str::<Fault>(body).ok().and_then(known);
        Self::Refused {
            status,
            why: why(body),
            fault: fault.map(Box::new),
        }
    }
}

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
    /// The same, from somebody who opened the safe: what says so goes with it.
    Proven {
        with: String,
        proof: String,
    },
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
    let mut answer = send(&method, at, &body).await?;
    if answer.status() == 401 {
        match session::renew().await {
            Ok(()) => answer = send(&method, at, &body).await?,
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

async fn send(method: &Method, at: &str, body: &Body) -> Asked<Response> {
    let mut asked = RequestBuilder::new(at)
        .method(method.clone())
        .credentials(RequestCredentials::Include);
    if let Some(token) = session::token() {
        asked = asked.header("Authorization", &format!("Bearer {token}"));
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
        Body::Proven { with, proof } => {
            let asked = asked.header("Content-Type", "application/json");
            asked.header("x-vault-proof", proof).body(with.clone())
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
    Err(Failure::refused(status, &body))
}

async fn read<T: DeserializeOwned>(answer: Response, at: &str) -> Asked<T> {
    let body = answer.text().await.map_err(|_| Failure::Unreachable)?;
    parsed(&body, at)
}

fn parsed<T: DeserializeOwned>(body: &str, at: &str) -> Asked<T> {
    serde_json::from_str(body).map_err(|error| {
        leptos::logging::error!("{at}: {error}");
        Failure::Unreadable {
            what: at.split('?').next().unwrap_or(at).to_string(),
        }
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

/// What stops a file on its way.
#[derive(Clone, Default)]
pub struct Stop(Rc<RefCell<Option<XmlHttpRequest>>>);

impl Stop {
    pub fn stops(&self) {
        if let Some(leaves) = self.0.take() {
            let _ = leaves.abort();
        }
    }
}

/// The same, told how much of it left, in hundredths: `fetch` does not say it.
pub async fn send_file_watched<T: DeserializeOwned>(
    at: &str,
    form: &FormData,
    far: impl Fn(u32) + 'static,
    stop: &Stop,
) -> Asked<T> {
    let far = Closure::<dyn Fn(ProgressEvent)>::new(move |event: ProgressEvent| {
        if event.length_computable() && event.total() > 0.0 {
            far((event.loaded() / event.total() * 100.0).round() as u32);
        }
    });
    let (mut status, mut body) = leaves(at, form, &far, stop).await?;
    if status == 401 && session::renew().await.is_ok() {
        (status, body) = leaves(at, form, &far, stop).await?;
    }
    if status == 401 {
        session::over();
    }
    match status {
        200..=299 => parsed(&body, at),
        _ => Err(Failure::refused(status, &body)),
    }
}

/// One round trip: its number, and what was answered.
async fn leaves(
    at: &str,
    form: &FormData,
    far: &Closure<dyn Fn(ProgressEvent)>,
    stop: &Stop,
) -> Asked<(u16, String)> {
    let starts = || {
        let it = XmlHttpRequest::new()?;
        it.open("POST", at)?;
        it.set_with_credentials(true);
        it.set_timeout(FILE_MS);
        if let Some(token) = session::token() {
            it.set_request_header("Authorization", &format!("Bearer {token}"))?;
        }
        it.upload()?
            .set_onprogress(Some(far.as_ref().unchecked_ref()));
        Ok::<_, JsValue>(it)
    };
    let it = starts().map_err(|_| Failure::Unreachable)?;
    // It was stopped before it began.
    stop.0.replace(Some(it.clone()));
    let is_late = Rc::new(Cell::new(false));
    let late = {
        let is_late = is_late.clone();
        Closure::<dyn Fn()>::new(move || is_late.set(true))
    };
    it.set_ontimeout(Some(late.as_ref().unchecked_ref()));
    let ends = Promise::new(&mut |ends, _| it.set_onloadend(Some(&ends)));
    it.send_with_opt_form_data(Some(form))
        .map_err(|_| Failure::Unreachable)?;
    let _ = JsFuture::from(ends).await;
    stop.0.replace(None);
    match it.status().unwrap_or(0) {
        0 if is_late.get() => Err(Failure::Late),
        0 => Err(Failure::Unreachable),
        status => Ok((
            status,
            it.response_text().ok().flatten().unwrap_or_default(),
        )),
    }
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

/// The same, with what the server gave to whoever opened the safe.
pub async fn write_proven<T: DeserializeOwned>(
    method: Method,
    at: &str,
    with: &impl Serialize,
    proof: String,
) -> Asked<T> {
    let with = serde_json::to_string(with).unwrap_or_default();
    read(ask(method, at, Body::Proven { with, proof }).await?, at).await
}

/// The same, for the routes that open a session: with no token, and nothing to renew.
pub(crate) async fn open<T: DeserializeOwned>(
    method: Method,
    at: &str,
    with: Option<&impl Serialize>,
) -> Asked<T> {
    let body = Body::of(with);
    read(refused(send(&method, at, &body).await?).await?, at).await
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
