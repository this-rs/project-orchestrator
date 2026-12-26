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
pub(crate) fn attach<S>(router: Router, files: S) -> Router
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
        let app = attach(Router::new(), files);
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
