//! Only the local qualification WebView installs the read-only profile accessor.
use leptos::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;

use super::{Facts, Section, reading, show};
use crate::api::{Asked, Failure};
use crate::tr;

#[derive(Clone, Copy, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Saved {
    port: u16,
    http_enabled: bool,
    auto_update_app: bool,
    auto_update_cli: bool,
    custom_cli: bool,
    custom_path: bool,
}

fn local(protocol: &str, host: &str) -> bool {
    matches!(
        (protocol, host),
        ("tauri:", "localhost") | ("http:" | "https:", "tauri.localhost")
    )
}

fn accessor() -> Option<js_sys::Function> {
    let at = window().location();
    if !local(&at.protocol().ok()?, &at.host().ok()?) {
        return None;
    }
    js_sys::Reflect::get(&window(), &"__PO_DESKTOP_PREFERENCES__".into())
        .ok()?
        .dyn_into()
        .ok()
}

pub(super) fn available() -> bool {
    accessor().is_some()
}

async fn read() -> Asked<Saved> {
    let request = accessor()
        .ok_or(Failure::Unreachable)?
        .call0(&window())
        .map_err(|_| Failure::Unreachable)?;
    let result = JsFuture::from(js_sys::Promise::resolve(&request))
        .await
        .map_err(|_| Failure::Unreachable)?;
    serde_json::from_str(&result.as_string().unwrap_or_default()).map_err(|_| Failure::Unreadable {
        what: tr!("front.desktop.title"),
    })
}

fn choice(key: &'static str, enabled: bool) -> AnyView {
    let text = if enabled {
        tr!("front.ops.enabled")
    } else {
        tr!("front.ops.disabled")
    };
    view! { <span data-preference=key data-value=enabled.to_string()>{text}</span> }.into_any()
}

#[component]
pub(super) fn Preferences() -> impl IntoView {
    show(reading(read), move |saved| {
        let port = saved.port.to_string();
        let facts = vec![
            (
                tr!("front.desktop.port"),
                view! { <span data-preference="port">{port}</span> }.into_any(),
            ),
            (
                "HTTP".to_owned(),
                choice("http_enabled", saved.http_enabled),
            ),
            (
                tr!("front.desktop.app"),
                choice("auto_update_app", saved.auto_update_app),
            ),
            (
                tr!("front.desktop.cli"),
                choice("auto_update_cli", saved.auto_update_cli),
            ),
            (
                tr!("front.desktop.binary"),
                choice("custom_cli", saved.custom_cli),
            ),
            (
                tr!("front.desktop.path"),
                choice("custom_path", saved.custom_path),
            ),
        ];
        view! {
            <Section title=tr!("front.desktop.title") says=tr!("front.desktop.hint")>
                <div data-desktop-preferences="readonly"><Facts items=facts /></div>
            </Section>
        }
        .into_any()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_web_origins_do_not_display_desktop_settings() {
        for (scheme, host) in [
            ("https:", "localhost"),
            ("https:", "example.com"),
            ("http:", "tauri.localhost:8000"),
        ] {
            assert!(!local(scheme, host));
        }
        assert!(local("tauri:", "localhost"));
        assert!(local("http:", "tauri.localhost"));
    }

    #[test]
    fn only_a_bounded_set_of_non_sensitive_choices_is_read() {
        let mut saved = serde_json::json!({
            "port": 7182, "http_enabled": false, "auto_update_app": false,
            "auto_update_cli": true, "custom_cli": false, "custom_path": true
        });
        let value: Saved = serde_json::from_value(saved.clone()).unwrap();
        assert_eq!(value.port, 7182);
        assert!(value.auto_update_cli && value.custom_path);
        saved["process_path"] = "/private".into();
        assert!(serde_json::from_value::<Saved>(saved).is_err());
    }
}
