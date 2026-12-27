//! How the files of the front ends reach a browser: which page answers an address, how long each file is kept, and that
//! they travel compressed. The same from the disk (`ServeDir`) and from the binary (`embedded-frontend`).

use axum::extract::Request;
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Router;
use tower_http::compression::predicate::{NotForContentType, Predicate};
use tower_http::compression::{CompressionLayer, DefaultPredicate};

/// Where the screens in Leptos are (`front/`), next to the React ones: `dist/next/`, under `/next/`. Each has its own page
/// for the addresses that only the browser knows.
pub(crate) const NEXT: &str = "next";

/// Whether an address is one of the screens in Leptos.
pub(crate) fn is_next(path: &str) -> bool {
    path.split('/').next() == Some(NEXT)
}

/// The page that answers an address of the screens, in `dist/`.
pub(crate) fn page_of(path: &str) -> String {
    match is_next(path) {
        true => format!("{NEXT}/index.html"),
        false => "index.html".to_string(),
    }
}

/// A package with only a Trunk application needs no CLI flag. When both
/// indexes exist the legacy entry points remain available unless explicitly
/// disabled. The choice is fixed for the lifetime of this router.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Mixed,
    Leptos,
}

impl Mode {
    fn choose(only: bool, next: bool, legacy: bool) -> Self {
        if only || (next && !legacy) {
            Self::Leptos
        } else {
            Self::Mixed
        }
    }

    pub(crate) fn detect(dist: &str, only: bool) -> Self {
        let has = |file: &str| has_file(dist, file);
        Self::choose(only, has("next/index.html"), has("index.html"))
    }
}

#[cfg(feature = "embedded-frontend")]
pub(crate) fn has_file(_dist: &str, path: &str) -> bool {
    super::embedded_frontend::contains(path)
}

#[cfg(not(feature = "embedded-frontend"))]
pub(crate) fn has_file(dist: &str, path: &str) -> bool {
    std::path::Path::new(dist).join(path).is_file()
}

/// Only browser entry points are mapped. Backend namespaces and root
/// assets must never fall through to either single-page application.
fn legacy(path: &str) -> Option<String> {
    let path = path.trim_end_matches('/');
    match path {
        ""
        | "/index.html"
        | "/workspace-selector"
        | "/login"
        | "/setup"
        | "/workspaces"
        | "/next"
        | "/next/index.html" => Some("/next/".to_owned()),
        "/settings" | "/providers" | "/vault" => Some(format!("/next{path}")),
        "/projects" | "/plans" | "/tasks" | "/notes" | "/milestones" | "/code" | "/today" => {
            Some(format!("/next/?open={}", &path[1..]))
        }
        _ => {
            if let Some(slug) = path.strip_prefix("/workspaces/") {
                return (!slug.is_empty() && !slug.contains('/'))
                    .then(|| format!("/next/workspace/{slug}/overview"));
            }
            let rest = path.strip_prefix("/workspace/")?;
            if rest.is_empty() || rest.starts_with('/') {
                return None;
            }
            Some(if rest.contains('/') {
                format!("/next/workspace/{rest}")
            } else {
                format!("/next/workspace/{rest}/overview")
            })
        }
    }
}

/// Apply the same restrictions before disk and embedded file lookup. This
/// middleware is below the explicit API routers and only sees fallback traffic.
async fn serve(
    axum::extract::State(mode): axum::extract::State<Mode>,
    mut asked: Request,
    next: Next,
) -> Response {
    use axum::http::Method;
    let uri = asked.uri();
    let path = uri.path();
    if path == "/next/po-mode.json" && matches!(*asked.method(), Method::GET | Method::HEAD) {
        let live = mode == Mode::Leptos;
        return axum::Json(serde_json::json!({"leptos_only": live})).into_response();
    }
    if mode == Mode::Mixed {
        return next.run(asked).await;
    }
    if !matches!(*asked.method(), Method::GET | Method::HEAD) {
        return StatusCode::NOT_FOUND.into_response();
    }
    // Never pass a path that can resolve out of the selected document root.
    if path.contains('\\')
        || path.split('/').any(|piece| {
            let piece = piece.to_ascii_lowercase().replace("%2e", ".");
            matches!(piece.as_str(), "." | "..") || piece.contains("%2f") || piece.contains("%5c")
        })
    {
        return StatusCode::NOT_FOUND.into_response();
    }
    if matches!(
        path,
        "/auth/callback" | "/next/settings" | "/next/providers" | "/next/vault"
    ) || (path.starts_with("/next/workspace/") && !super::routes::is_static_asset(path))
        || path == "/next/"
    {
        // Keep a single-use provider code in the original browser URL. No
        // redirect, and no query string passed to the static file service.
        *asked.uri_mut() = axum::http::Uri::from_static("/next/index.html");
        return next.run(asked).await;
    }
    if let Some(mut target) = legacy(path) {
        if let Some(query) = uri.query() {
            target.push(if target.contains('?') { '&' } else { '?' });
            target.push_str(query);
        }
        let Ok(at) = HeaderValue::from_str(&target) else {
            return StatusCode::BAD_REQUEST.into_response();
        };
        return (StatusCode::TEMPORARY_REDIRECT, [(header::LOCATION, at)]).into_response();
    }
    if !path.starts_with("/next/") {
        return StatusCode::NOT_FOUND.into_response();
    }
    next.run(asked).await
}

/// Whoever opens the screens gets those of the server that runs. WKWebView (Tauri desktop) keeps what says nothing, in
/// `~/Library/WebKit/` and `~/Library/Caches/<bundle-id>/`, even after another version is installed.
const NEVER: &str = "no-cache, no-store, must-revalidate";
const FOR_EVER: &str = "public, max-age=31536000, immutable";

/// How long a file is kept. For ever, when its name changes with what it holds: Vite's (`assets/`), and what Trunk hashed.
fn how_long(path: &str) -> &'static str {
    let path = path.trim_start_matches('/');
    if path.starts_with("assets/") || is_hashed(path) {
        FOR_EVER
    } else {
        NEVER
    }
}

/// Trunk writes the hash of what it builds in the name of the file: `po-front-6f3a…_bg.wasm`, `po-9c1e….css`.
fn is_hashed(path: &str) -> bool {
    let name = path
        .strip_prefix(NEXT)
        .and_then(|name| name.split_once('.'));
    let stem = name.map(|(stem, _)| stem.trim_end_matches("_bg"));
    let hash = stem
        .and_then(|stem| stem.rsplit_once('-'))
        .map(|(_, hash)| hash);
    hash.is_some_and(|hash| hash.len() >= 15 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
}

async fn kept(asked: Request, next: Next) -> Response {
    let mut how_long = how_long(asked.uri().path());
    let mut answer = next.run(asked).await;
    // What is not there may come with the next version, under that name.
    if !answer.status().is_success() && answer.status() != StatusCode::NOT_MODIFIED {
        how_long = NEVER;
    }
    let how_long = HeaderValue::from_static(how_long);
    answer.headers_mut().insert(header::CACHE_CONTROL, how_long);
    answer
}

/// Serves the files to whatever address no route has.
pub(crate) fn attach<S>(router: Router, files: S, mode: Mode) -> Router
where
    S: tower::Service<Request, Error = std::convert::Infallible> + Clone + Send + Sync + 'static,
    S::Response: IntoResponse,
    S::Future: Send + 'static,
{
    // A font is compressed already, as the images, which the default leaves alone.
    let worth_it = DefaultPredicate::new().and(NotForContentType::const_new("font/"));
    let files = tower::ServiceBuilder::new()
        .layer(CompressionLayer::new().compress_when(worth_it))
        .layer(axum::middleware::from_fn(kept))
        .layer(axum::middleware::from_fn_with_state(mode, serve))
        .service(files);
    router.fallback_service(files)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::header::{ACCEPT_ENCODING, CACHE_CONTROL, CONTENT_ENCODING};
    use tower::ServiceExt;

    #[test]
    fn two_indexes_preserve_the_old_entry_point_unless_forced() {
        assert_eq!(Mode::choose(false, true, true), Mode::Mixed);
        assert_eq!(Mode::choose(false, false, true), Mode::Mixed);
        assert_eq!(Mode::choose(false, true, false), Mode::Leptos);
        assert_eq!(Mode::choose(true, true, true), Mode::Leptos);
    }

    async fn get(app: &Router, path: &str) -> Response {
        let req = Request::get(path).body(Body::empty()).unwrap();
        app.clone().oneshot(req).await.unwrap()
    }

    async fn body(response: Response) -> String {
        let bytes = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn only_known_addresses_redirect_and_the_callback_stays_put() {
        let files = tower::service_fn(|asked: Request| async move {
            Ok::<_, std::convert::Infallible>(asked.uri().to_string())
        });
        let api = Router::new().route("/health", axum::routing::get(|| async { "up" }));
        let app = attach(api, files, Mode::Leptos);
        for (old, new) in [
            ("/", "/next/"),
            ("/next", "/next/"),
            ("/login", "/next/"),
            ("/setup", "/next/"),
            ("/settings", "/next/settings"),
            ("/providers", "/next/providers"),
            ("/vault", "/next/vault"),
            ("/code", "/next/?open=code"),
            ("/today", "/next/?open=today"),
            ("/workspace/acme", "/next/workspace/acme/overview"),
            ("/workspaces/acme", "/next/workspace/acme/overview"),
            (
                "/workspace/acme/notes/42?tab=a",
                "/next/workspace/acme/notes/42?tab=a",
            ),
            ("/projects?sort=name", "/next/?open=projects&sort=name"),
        ] {
            let res = get(&app, old).await;
            assert_eq!(res.status(), StatusCode::TEMPORARY_REDIRECT, "{old}");
            assert_eq!(res.headers()[header::LOCATION], new);
            assert_eq!(res.headers()[CACHE_CONTROL], NEVER);
        }
        for path in [
            "/auth/callback?code=one-time",
            "/next/",
            "/next/workspace/acme/notes",
        ] {
            let res = get(&app, path).await;
            assert_eq!(res.status(), StatusCode::OK);
            assert_eq!(body(res).await, "/next/index.html");
        }
        for path in [
            "/api/unknown",
            "/ws/unknown",
            "/assets/js.js",
            "/next/%2e%2e/index.html",
            "/workspace/%2fsite",
        ] {
            assert_eq!(
                get(&app, path).await.status(),
                StatusCode::NOT_FOUND,
                "{path}"
            );
        }
        let post = Request::post("/login").body(Body::empty()).unwrap();
        assert_eq!(
            app.clone().oneshot(post).await.unwrap().status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(body(get(&app, "/health").await).await, "up");
        let response = get(&app, "/next/po-mode.json").await;
        assert_eq!(response.headers()[CACHE_CONTROL], NEVER);
        assert_eq!(body(response).await, r#"{"leptos_only":true}"#);
    }

    #[cfg(not(feature = "embedded-frontend"))]
    #[tokio::test]
    async fn standalone_hides_even_an_installed_react_bundle() {
        let dir = tempfile::tempdir().unwrap();
        let dist = dir.path();
        std::fs::create_dir(dist.join("next")).unwrap();
        std::fs::create_dir(dist.join("assets")).unwrap();
        std::fs::write(dist.join("next/index.html"), "leptos").unwrap();
        std::fs::write(dist.join("next/app.wasm"), "wasm").unwrap();
        let make = |only| {
            let mode = Mode::detect(dist.to_str().unwrap(), only);
            attach(
                Router::new(),
                tower_http::services::ServeDir::new(dist),
                mode,
            )
        };
        assert_eq!(
            get(&make(false), "/").await.status(),
            StatusCode::TEMPORARY_REDIRECT
        );
        std::fs::write(dist.join("index.html"), "react").unwrap();
        std::fs::write(dist.join("assets/app.js"), "old").unwrap();
        let both = make(false);
        assert_eq!(body(get(&both, "/").await).await, "react");
        assert_eq!(
            body(get(&both, "/next/po-mode.json").await).await,
            r#"{"leptos_only":false}"#
        );
        let only = make(true);
        assert_eq!(
            body(get(&only, "/next/workspace/a/notes").await).await,
            "leptos"
        );
        assert_eq!(body(get(&only, "/next/app.wasm").await).await, "wasm");
        assert_eq!(
            get(&only, "/assets/app.js").await.status(),
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            get(&only, "/next/workspace/a/missing.js").await.status(),
            StatusCode::NOT_FOUND
        );
    }

    #[test]
    fn what_carries_the_hash_of_what_it_holds_is_kept_for_ever() {
        for its_name in [
            "/assets/index-B7x9zK_2.js",
            "/next/po-front-6f3a1c0de4b59a72_bg.wasm",
            "/next/po-front-6f3a1c0de4b59a72.js",
            "/next/po-9c1e55f0ab12de34.css",
        ] {
            assert_eq!(how_long(its_name), FOR_EVER, "{its_name}");
        }
        for its_name in [
            "/",
            "/index.html",
            "/next/index.html",
            "/next/logo-192.png",
            "/next/texts/fr.json",
            "/next/workspace/a-0123456789abcdef0/decisions",
            "/po-9c1e55f0ab12de34.css",
        ] {
            assert_eq!(how_long(its_name), NEVER, "{its_name}");
        }
    }

    #[tokio::test]
    async fn a_file_travels_compressed_and_what_is_missing_is_not_kept() {
        let files = tower::service_fn(|asked: Request| async move {
            let answer = match asked.uri().path() {
                "/assets/a.js" => {
                    ([("content-type", "text/javascript")], "x".repeat(4_000)).into_response()
                }
                "/assets/a.woff2" => {
                    ([("content-type", "font/woff2")], "x".repeat(4_000)).into_response()
                }
                _ => StatusCode::NOT_FOUND.into_response(),
            };
            Ok::<_, std::convert::Infallible>(answer)
        });
        let app = attach(Router::new(), files, Mode::Mixed);
        let get = |at: &'static str| {
            let asked = Request::get(at).header(ACCEPT_ENCODING, "gzip, br");
            app.clone().oneshot(asked.body(Body::empty()).unwrap())
        };
        let script = get("/assets/a.js").await.unwrap();
        assert_eq!(script.headers()[CONTENT_ENCODING], "gzip");
        assert_eq!(script.headers()[CACHE_CONTROL], FOR_EVER);
        assert_eq!(script.headers()["vary"], "accept-encoding");
        let sent = axum::body::to_bytes(script.into_body(), 10_000)
            .await
            .unwrap();
        assert!(sent.len() < 400, "{}", sent.len());

        let font = get("/assets/a.woff2").await.unwrap();
        assert!(!font.headers().contains_key(CONTENT_ENCODING));
        assert_eq!(font.headers()[CACHE_CONTROL], FOR_EVER);
        let gone = get("/assets/gone.js").await.unwrap();
        assert_eq!(
            (gone.status(), &gone.headers()[CACHE_CONTROL]),
            (StatusCode::NOT_FOUND, &NEVER.parse().unwrap())
        );
    }
}
