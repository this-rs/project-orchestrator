//! In-process transport: drive the engine's real router without a socket.
//!
//! The desktop app opens no HTTP listener by default. Its window still talks
//! to the same handlers, with the same state and middlewares, by handing each
//! request to the router the listener would have served
//! ([`crate::EngineRouter`]) through `tower::ServiceExt::oneshot`.
//!
//! Three things a browser does for an HTTP client are done here instead:
//!
//! * **Cookies.** Session cookies are kept natively, in a [`CookieJar`], and
//!   never reach the web page: `Set-Cookie` is consumed here and removed from
//!   the response, `Cookie` is added to the next requests. An `HttpOnly`
//!   session stays out of the page's JavaScript, as it would in a browser.
//! * **Peer address.** Handlers that read the TCP peer (`ConnectInfo`, used by
//!   rate limiters) see the loopback address: the caller is this process.
//! * **Bodies.** Text bodies travel as strings; anything that is not valid
//!   UTF-8 travels as base64.
//!
//! Streaming responses (`text/event-stream`) and WebSocket upgrades are not
//! request/response exchanges and are refused here with a typed error; they
//! have their own channel.

use std::net::SocketAddr;
use std::sync::Mutex;

use axum::body::Body;
use axum::http::{header, HeaderName, HeaderValue, Method, Request};
use base64::Engine as _;
use serde::{Deserialize, Serialize};
use tower::ServiceExt;

/// Largest response body accepted through the in-process transport.
pub const MAX_RESPONSE_BYTES: usize = 256 * 1024 * 1024;

/// Headers a caller may not set: they describe the connection, the cookies
/// (owned by the [`CookieJar`]) or the peer, none of which the page controls.
const CALLER_FORBIDDEN_HEADERS: &[&str] = &[
    "cookie",
    "host",
    "connection",
    "content-length",
    "transfer-encoding",
    "upgrade",
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
];

/// One request from the window.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct InProcessRequest {
    /// HTTP method, e.g. `GET`.
    pub method: String,
    /// Origin-relative path with its query string, e.g. `/api/projects?limit=5`.
    pub path: String,
    /// Request headers, in order. Connection, cookie and peer headers are
    /// refused ([`CALLER_FORBIDDEN_HEADERS`]).
    #[serde(default)]
    pub headers: Vec<(String, String)>,
    /// UTF-8 body.
    #[serde(default)]
    pub body: Option<String>,
    /// Binary body, base64 (standard alphabet). Exclusive with `body`.
    #[serde(default)]
    pub body_base64: Option<String>,
}

/// The response the window receives.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct InProcessResponse {
    pub status: u16,
    /// Response headers, `Set-Cookie` removed (consumed by the jar).
    pub headers: Vec<(String, String)>,
    /// The body when it is valid UTF-8.
    pub body: Option<String>,
    /// The body, base64, when it is not.
    pub body_base64: Option<String>,
}

/// Why a request could not be exchanged in-process.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize)]
#[serde(tag = "kind", content = "detail", rename_all = "snake_case")]
pub enum InProcessError {
    /// The request itself is malformed (method, path, header, body).
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    /// The route answers with a stream or an upgrade: use the stream channel.
    #[error("{0} is a stream, not a request/response exchange")]
    NotAnExchange(String),
    /// The response body exceeds [`MAX_RESPONSE_BYTES`] or failed to read.
    #[error("response body unreadable: {0}")]
    Body(String),
}

/// Cookies set by the engine, kept natively for the window.
///
/// Deliberately small: one origin (the engine), cookies keyed by name, removal
/// on `Max-Age<=0` or an empty value. Paths, domains and expiry dates beyond
/// that are not needed by an engine that serves one client.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CookieJar {
    cookies: Vec<(String, String)>,
}

impl CookieJar {
    /// The `Cookie` header for the next request, if any cookie is held.
    pub fn header(&self) -> Option<String> {
        if self.cookies.is_empty() {
            return None;
        }
        Some(
            self.cookies
                .iter()
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join("; "),
        )
    }

    /// Apply one `Set-Cookie` header value.
    pub fn store(&mut self, set_cookie: &str) {
        let mut parts = set_cookie.split(';');
        let Some((name, value)) = parts.next().and_then(|kv| kv.split_once('=')) else {
            return;
        };
        let name = name.trim().to_string();
        if name.is_empty() {
            return;
        }
        let value = value.trim().trim_matches('"').to_string();
        let expired = parts.any(|attr| {
            let attr = attr.trim();
            attr.len() > 8
                && attr[..8].eq_ignore_ascii_case("max-age=")
                && attr[8..].trim().parse::<i64>().is_ok_and(|age| age <= 0)
        });
        self.cookies.retain(|(k, _)| *k != name);
        if !expired && !value.is_empty() {
            self.cookies.push((name, value));
        }
    }

    pub fn is_empty(&self) -> bool {
        self.cookies.is_empty()
    }
}

fn build_request(
    req: InProcessRequest,
    jar: &Mutex<CookieJar>,
) -> Result<Request<Body>, InProcessError> {
    let method = Method::from_bytes(req.method.trim().to_ascii_uppercase().as_bytes())
        .map_err(|_| InProcessError::InvalidRequest(format!("method '{}'", req.method)))?;
    // Origin-relative only: an absolute URL or a scheme-relative `//host` would
    // name another origin than the engine.
    if !req.path.starts_with('/') || req.path.starts_with("//") {
        return Err(InProcessError::InvalidRequest(format!(
            "path '{}' must be origin-relative (start with a single '/')",
            req.path
        )));
    }
    let mut builder = Request::builder().method(method).uri(&req.path);
    for (name, value) in &req.headers {
        let lower = name.trim().to_ascii_lowercase();
        if CALLER_FORBIDDEN_HEADERS.contains(&lower.as_str()) {
            return Err(InProcessError::InvalidRequest(format!(
                "header '{name}' is set by the transport, not by the caller"
            )));
        }
        let name = HeaderName::from_bytes(lower.as_bytes())
            .map_err(|_| InProcessError::InvalidRequest(format!("header name '{name}'")))?;
        let value = HeaderValue::from_str(value)
            .map_err(|_| InProcessError::InvalidRequest(format!("header value of '{name}'")))?;
        builder = builder.header(name, value);
    }
    if let Some(cookie) = jar.lock().unwrap_or_else(|p| p.into_inner()).header() {
        let value = HeaderValue::from_str(&cookie)
            .map_err(|_| InProcessError::InvalidRequest("stored cookie".into()))?;
        builder = builder.header(header::COOKIE, value);
    }
    let body = match (req.body, req.body_base64) {
        (Some(_), Some(_)) => {
            return Err(InProcessError::InvalidRequest(
                "body and bodyBase64 are exclusive".into(),
            ))
        }
        (Some(text), None) => Body::from(text),
        (None, Some(b64)) => Body::from(
            base64::engine::general_purpose::STANDARD
                .decode(b64.as_bytes())
                .map_err(|e| InProcessError::InvalidRequest(format!("bodyBase64: {e}")))?,
        ),
        (None, None) => Body::empty(),
    };
    let mut request = builder
        .body(body)
        .map_err(|e| InProcessError::InvalidRequest(e.to_string()))?;
    // The caller is this process: handlers reading the peer see loopback.
    request
        .extensions_mut()
        .insert(axum::extract::ConnectInfo(SocketAddr::from((
            [127, 0, 0, 1],
            0,
        ))));
    // Trust frontier of the native transport. `build_request` is reached only from
    // `dispatch`, i.e. from the desktop's IPC after its origin check; the HTTP listener
    // never builds its requests here. The native OIDC routes accept a request only
    // when this marker is present, and a header can never set it.
    crate::auth::native_login::NativeTransport::mark(request.extensions_mut());
    Ok(request)
}

/// Exchange one request with the engine's router, without a socket.
pub async fn dispatch(
    router: axum::Router,
    jar: &Mutex<CookieJar>,
    req: InProcessRequest,
) -> Result<InProcessResponse, InProcessError> {
    let path = req.path.clone();
    let request = build_request(req, jar)?;
    let response = router
        .oneshot(request)
        .await
        .unwrap_or_else(|never| match never {});

    let status = response.status();
    let content_type = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if status == axum::http::StatusCode::SWITCHING_PROTOCOLS
        || content_type.starts_with("text/event-stream")
    {
        return Err(InProcessError::NotAnExchange(path));
    }

    let (parts, body) = response.into_parts();
    let mut headers = Vec::with_capacity(parts.headers.len());
    {
        let mut jar = jar.lock().unwrap_or_else(|p| p.into_inner());
        for (name, value) in &parts.headers {
            let Ok(value) = value.to_str() else { continue };
            if name == header::SET_COOKIE {
                jar.store(value);
            } else {
                headers.push((name.as_str().to_string(), value.to_string()));
            }
        }
    }
    let bytes = axum::body::to_bytes(body, MAX_RESPONSE_BYTES)
        .await
        .map_err(|e| InProcessError::Body(e.to_string()))?;
    let (body, body_base64) = match String::from_utf8(bytes.to_vec()) {
        Ok(text) => (Some(text), None),
        Err(_) => (
            None,
            Some(base64::engine::general_purpose::STANDARD.encode(&bytes)),
        ),
    };
    Ok(InProcessResponse {
        status: status.as_u16(),
        headers,
        body,
        body_base64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::extract::ConnectInfo;
    use axum::routing::{get, post};

    fn router() -> axum::Router {
        axum::Router::new()
            .route("/health", get(|| async { "ok" }))
            .route(
                "/login",
                post(|| async {
                    (
                        [(header::SET_COOKIE, "po_session=abc123; HttpOnly; Path=/")],
                        "in",
                    )
                }),
            )
            .route(
                "/logout",
                post(|| async { ([(header::SET_COOKIE, "po_session=; Max-Age=0")], "out") }),
            )
            .route(
                "/whoami",
                get(|headers: axum::http::HeaderMap| async move {
                    headers
                        .get(header::COOKIE)
                        .map(|v| v.to_str().unwrap().to_string())
                        .unwrap_or_else(|| "anonymous".into())
                }),
            )
            .route(
                "/echo",
                post(|body: axum::body::Bytes| async move { body }),
            )
            .route(
                "/peer",
                get(|ConnectInfo(peer): ConnectInfo<SocketAddr>| async move {
                    peer.ip().to_string()
                }),
            )
            .route(
                "/events",
                get(|| async { ([(header::CONTENT_TYPE, "text/event-stream")], "data: x\n\n") }),
            )
    }

    /// Answers whether the request carries the native transport marker.
    fn marker_probe() -> axum::Router {
        axum::Router::new().route(
            "/probe",
            get(|parts: axum::http::request::Parts| async move {
                if crate::auth::native_login::NativeTransport::is_present(&parts.extensions) {
                    "native"
                } else {
                    "other"
                }
            }),
        )
    }

    #[tokio::test]
    async fn only_the_in_process_transport_carries_the_native_marker() {
        // Through the IPC path: marked.
        let jar = Mutex::default();
        let via_ipc = dispatch(marker_probe(), &jar, req("GET", "/probe"))
            .await
            .unwrap();
        assert_eq!(via_ipc.body.as_deref(), Some("native"));

        // The same router reached the way the HTTP listener serves a request: not marked,
        // and a header claiming the transport changes nothing.
        let http = marker_probe()
            .oneshot(
                Request::builder()
                    .uri("/probe")
                    .header("x-po-native", "true")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = axum::body::to_bytes(http.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(&body[..], b"other");
    }

    fn req(method: &str, path: &str) -> InProcessRequest {
        InProcessRequest {
            method: method.into(),
            path: path.into(),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn a_request_reaches_the_real_handler_and_returns_its_answer() {
        let jar = Mutex::default();
        let resp = dispatch(router(), &jar, req("get", "/health"))
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(resp.body.as_deref(), Some("ok"));
        let resp = dispatch(router(), &jar, req("GET", "/missing"))
            .await
            .unwrap();
        assert_eq!(resp.status, 404);
    }

    #[tokio::test]
    async fn the_session_cookie_is_kept_natively_and_never_reaches_the_page() {
        let jar = Mutex::default();
        let login = dispatch(router(), &jar, req("POST", "/login"))
            .await
            .unwrap();
        assert!(
            login.headers.iter().all(|(k, _)| k != "set-cookie"),
            "Set-Cookie must be consumed by the jar: {:?}",
            login.headers
        );
        let me = dispatch(router(), &jar, req("GET", "/whoami"))
            .await
            .unwrap();
        assert_eq!(me.body.as_deref(), Some("po_session=abc123"));

        dispatch(router(), &jar, req("POST", "/logout"))
            .await
            .unwrap();
        assert!(
            jar.lock().unwrap().is_empty(),
            "Max-Age=0 removes the cookie"
        );
        let me = dispatch(router(), &jar, req("GET", "/whoami"))
            .await
            .unwrap();
        assert_eq!(me.body.as_deref(), Some("anonymous"));
    }

    #[tokio::test]
    async fn the_page_cannot_forge_cookies_peers_or_other_origins() {
        let jar = Mutex::default();
        for forbidden in ["Cookie", "Host", "X-Forwarded-For", "Upgrade"] {
            let mut r = req("GET", "/whoami");
            r.headers.push((forbidden.into(), "x".into()));
            let err = dispatch(router(), &jar, r).await.unwrap_err();
            assert!(
                matches!(err, InProcessError::InvalidRequest(_)),
                "{forbidden}: {err}"
            );
        }
        for path in [
            "http://evil.example/api",
            "//evil.example/api",
            "api/projects",
        ] {
            let err = dispatch(router(), &jar, req("GET", path))
                .await
                .unwrap_err();
            assert!(matches!(err, InProcessError::InvalidRequest(_)), "{path}");
        }
        let err = dispatch(router(), &jar, req("NOT A METHOD", "/health"))
            .await
            .unwrap_err();
        assert!(matches!(err, InProcessError::InvalidRequest(_)));
    }

    #[tokio::test]
    async fn custom_headers_reach_handlers_and_malformed_headers_are_refused() {
        let router = axum::Router::new().route(
            "/version",
            get(|headers: axum::http::HeaderMap| async move {
                headers["x-client-version"].to_str().unwrap().to_owned()
            }),
        );
        let jar = Mutex::default();
        let mut input = req("GET", "/version");
        input.headers = vec![(" X-Client-Version ".into(), "1.0".into())];
        let response = dispatch(router.clone(), &jar, input.clone()).await.unwrap();
        assert_eq!(response.body.as_deref(), Some("1.0"));

        for (name, value, detail) in [
            ("x client", "1.0", "header name 'x client'"),
            (
                "x-client-version",
                "1.0\n",
                "header value of 'x-client-version'",
            ),
        ] {
            input.headers = vec![(name.into(), value.into())];
            assert_eq!(
                dispatch(router.clone(), &jar, input.clone())
                    .await
                    .unwrap_err(),
                InProcessError::InvalidRequest(detail.into())
            );
        }
    }

    #[tokio::test]
    async fn handlers_reading_the_peer_see_this_machine() {
        let jar = Mutex::default();
        let resp = dispatch(router(), &jar, req("GET", "/peer")).await.unwrap();
        assert_eq!(resp.body.as_deref(), Some("127.0.0.1"));
    }

    #[tokio::test]
    async fn bodies_travel_as_text_or_base64() {
        let jar = Mutex::default();
        let mut r = req("POST", "/echo");
        r.body = Some("héllo".into());
        let resp = dispatch(router(), &jar, r).await.unwrap();
        assert_eq!(resp.body.as_deref(), Some("héllo"));

        let mut r = req("POST", "/echo");
        r.body_base64 = Some(base64::engine::general_purpose::STANDARD.encode([0xff, 0x00, 0x7f]));
        let resp = dispatch(router(), &jar, r).await.unwrap();
        assert_eq!(resp.body, None);
        assert_eq!(
            resp.body_base64.as_deref(),
            Some(
                base64::engine::general_purpose::STANDARD
                    .encode([0xff, 0x00, 0x7f])
                    .as_str()
            )
        );

        let mut r = req("POST", "/echo");
        r.body = Some("a".into());
        r.body_base64 = Some("YQ==".into());
        assert!(
            dispatch(router(), &jar, r).await.is_err(),
            "exclusive bodies"
        );
        let mut r = req("POST", "/echo");
        r.body_base64 = Some("***".into());
        assert!(
            dispatch(router(), &jar, r).await.is_err(),
            "malformed base64"
        );
    }

    #[tokio::test]
    async fn a_stream_is_refused_with_a_typed_error_instead_of_hanging() {
        let jar = Mutex::default();
        let err = dispatch(router(), &jar, req("GET", "/events"))
            .await
            .unwrap_err();
        assert_eq!(err, InProcessError::NotAnExchange("/events".into()));
    }

    #[test]
    fn the_jar_replaces_by_name_and_ignores_garbage() {
        let mut jar = CookieJar::default();
        jar.store("a=1; Path=/");
        jar.store("b=\"2\"");
        jar.store("a=3");
        jar.store("no-equals-sign");
        jar.store("=orphan");
        assert_eq!(jar.header().as_deref(), Some("b=2; a=3"));
        jar.store("b=2; max-age=-1");
        assert_eq!(jar.header().as_deref(), Some("a=3"));
    }
}
