//! W063, a test-only Leptos entry point. The browser has no network.
//! The sole accepted input is a reserved synthetic name. Neither the app
//! nor the other browser checks link to this example.
use leptos::prelude::*;
use po_contract::settings::ProvidersSeen;
use po_front::ui::{Field, Form};
use serde::Deserialize;
use serde_json::{Value, json};

const HOST: &str = "form.invalid";
const ROUTE: &str = "/api/chat/providers/ssh-host-key";

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Report {
    host_key: String,
    host_key_fingerprint: String,
}

fn request(host: &str, port: &str) -> Option<Value> {
    if host.trim() != HOST {
        return None;
    }
    let mut body = json!({"host":HOST});
    let digits = port.trim();
    if !digits.is_empty() {
        if !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let number = digits.parse::<std::num::NonZeroU16>().ok()?;
        body["ssh_port"] = json!(number);
    }
    Some(body)
}

fn decode(status: u16, body: Value) -> Option<Report> {
    if status != 200 {
        return None;
    }
    let report: Report = serde_json::from_value(body).ok()?;
    (!report.host_key.trim().is_empty() && !report.host_key_fingerprint.trim().is_empty())
        .then_some(report)
}

struct Fixture {
    providers: Value,
    calls: Vec<Value>,
}

impl Fixture {
    fn new() -> Self {
        let providers = json!({"providers":[
            {"id":"before","kind":"fixture","label":"Original","builtin":false,
             "is_default":true,"allowed_for_project":false,"health":{"state":"unknown"},
             "models":[{"id":"only"}]}
        ]});
        let _: ProvidersSeen = serde_json::from_value(providers.clone()).unwrap();
        Self {
            providers,
            calls: Vec::new(),
        }
    }

    // Only records a JSON contract in memory. No network client or provider writer.
    fn submit(&mut self, body: Value, failed: bool) -> Option<Report> {
        self.calls
            .push(json!({"method":"POST","path":ROUTE,"body":body}));
        if failed {
            return decode(403, json!({"error":"fixture refused"}));
        }
        decode(
            200,
            json!({
                "host_key":"synthetic <public label>",
                "host_key_fingerprint":"synthetic & unconfirmed"
            }),
        )
    }
}

#[component]
fn Diagnostic(fixture: RwSignal<Fixture>, open: RwSignal<bool>) -> impl IntoView {
    let host = RwSignal::new(String::new());
    let port = RwSignal::new(String::new());
    let failed = RwSignal::new(false);
    let response = RwSignal::new(None::<Option<Report>>);
    let submit = move || {
        let result = request(&host.get_untracked(), &port.get_untracked())
            .and_then(|body| fixture.write().submit(body, failed.get_untracked()));
        response.set(Some(result));
    };
    view! {
        <Form title="Offline diagnostic" save="Check fixture" open=open busy=RwSignal::new(false) on_save=submit>
            <fieldset on:input=move |_| response.set(None)>
                <Field label="Fixture host" value=host />
                <Field label="Optional port" value=port />
                <label><input id="deny" type="checkbox" on:change=move |e| failed.set(event_target_checked(&e)) />
                    "Simulate refusal"
                </label>
            </fieldset>
            {move || response.get().map(|reply| match reply {
                Some(report) => view! {
                    <div role="status">
                        <strong>"Unverified host identity"</strong>
                        <code id="observed-fingerprint">{report.host_key_fingerprint}</code>
                        <code id="observed-key">{report.host_key}</code>
                    </div>
                }.into_any(),
                None => view! {<p role="alert">"Unavailable"</p>}.into_any(),
            })}
        </Form>
    }
}

fn main() {
    leptos::mount::mount_to_body(|| {
        let fixture = RwSignal::new(Fixture::new());
        let open = RwSignal::new(false);
        view! {
            <button type="button" id="open" on:click=move |_| open.set(true)>"Open"</button>
            <pre id="providers">{move || fixture.read().providers.to_string()}</pre>
            <pre id="calls">{move || json!(fixture.read().calls).to_string()}</pre>
            {move || open.get().then(||view!{<Diagnostic fixture=fixture open=open />})}
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_synthetic_host_and_an_optional_valid_port() {
        for host in ["", "other.invalid", "two words"] {
            assert!(request(host, "22").is_none());
        }
        for port in ["0", "65536", "1.5", "+22", "-1", "xyz"] {
            assert!(request(HOST, port).is_none());
        }
        assert_eq!(request(HOST, ""), Some(json!({"host":HOST})));
        for port in [1u16, u16::MAX] {
            assert_eq!(
                request(HOST, &port.to_string()),
                Some(json!({"host":HOST,"ssh_port":port}))
            );
        }
    }

    #[test]
    fn incomplete_or_failed_reports_never_render_a_result() {
        for status in [201, 400, 403, 501] {
            assert!(decode(status, json!({"host_key":"a","host_key_fingerprint":"b"})).is_none());
        }
        for invalid in [
            json!({"host_key":"a"}),
            json!({"host_key_fingerprint":"b"}),
            json!({"host_key":" ","host_key_fingerprint":"b"}),
            json!({"host_key":"a","host_key_fingerprint":""}),
            json!({"host_key":"a","host_key_fingerprint":"b","provider_id":"other"}),
        ] {
            assert!(decode(200, invalid).is_none());
        }
    }

    #[test]
    fn the_registered_operation_cannot_write_providers_in_the_fixture() {
        let routes = include_str!("../../docs/parity/inventory.tsv");
        let operation = format!("R\t{ROUTE}\tPOST\t");
        assert!(routes.lines().any(|line| line.starts_with(&operation)
            && line.ends_with("\ttier=protected\th=i::scan_host_key")));
        let mut fixture = Fixture::new();
        let original = fixture.providers.clone();
        let body = request(HOST, "2099").unwrap();
        for refused in [false, true] {
            assert_eq!(fixture.submit(body.clone(), refused).is_none(), refused);
            assert_eq!(fixture.providers, original);
        }
        let call = json!({"method":"POST","path":ROUTE,"body":{"host":HOST,"ssh_port":2099}});
        assert_eq!(fixture.calls, [call.clone(), call]);
    }
}
