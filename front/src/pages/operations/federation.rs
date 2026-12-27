//! Declare only Streamable HTTP at the reviewed origin's /mcp endpoint.
//! A saved summary has no origin, so it cannot authorize a reconnect here.
use super::super::parts::{AddButton, filled};
use super::*;
use crate::ui::{Field, Form};
use serde::Serialize;

const SERVERS: &str = "/api/mcp-federation/servers";

#[derive(Clone, Debug, PartialEq, Serialize)]
struct Registration {
    server_id: String,
    display_name: String,
    transport: &'static str,
    url: String,
}

fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 48
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_'))
}

// Accept a bare origin, not userinfo, arbitrary path components or a query.
// The server stores its URL in clear text. Do not send headers or credentials.
fn origin(input: &str) -> Option<String> {
    let raw = input.trim();
    let at = web_sys::Url::new(raw).ok()?;
    let secure = at.protocol() == "https:";
    let local = at.protocol() == "http:" && at.hostname() == "127.0.0.1";
    let origin = at.origin();
    ((secure || local) && raw.trim_end_matches('/').eq_ignore_ascii_case(&origin)).then_some(origin)
}

impl Registration {
    fn confirms(&self, saved: &op::Server) -> bool {
        saved.id == self.server_id
            && saved.display_name == self.display_name
            && saved.transport_type == self.transport
            && saved.status == "connected"
    }
}

async fn connect(draft: Registration) -> Result<(), String> {
    let failed = || tr!("front.federation.failed");
    let taken = || tr!("front.federation.taken");
    // Disconnected entries are also registered. POST could replace them.
    let known: Vec<op::Server> = api::get(SERVERS).await.map_err(|_| failed())?;
    if known.iter().any(|s| s.id == draft.server_id) {
        return Err(taken());
    }
    // Never echo transport diagnostics. The remote response is untrusted.
    let ack: op::Server =
        api::write(Method::POST, SERVERS, &draft)
            .await
            .map_err(|why| match why {
                api::Failure::Refused { status: 409, .. } => taken(),
                _ => failed(),
            })?;
    let path = format!("{SERVERS}/{}", encoded(&draft.server_id));
    let actual: op::Server = api::get(&path).await.map_err(|_| failed())?;
    if !draft.confirms(&ack) || !draft.confirms(&actual) {
        return Err(failed());
    }
    Ok(())
}

#[component]
pub(super) fn Connect(read: Reading<Vec<op::Server>>) -> impl IntoView {
    let open = RwSignal::new(false);
    view! {
        <AddButton says=tr!("front.federation.add") on_press=move || open.set(true) />
        <Show when=move ||open.get()><Register open=open read=read /></Show>
    }
}

#[component]
fn Register(open: RwSignal<bool>, read: Reading<Vec<op::Server>>) -> impl IntoView {
    let id = RwSignal::new(String::new());
    let name = RwSignal::new(String::new());
    let address = RwSignal::new(String::new());
    let target = Memo::new(move |_| origin(&address.read()));
    let agreed = RwSignal::new(false);
    let error = RwSignal::new(None::<String>);
    let busy = RwSignal::new(false);
    let notices = use_notices();
    let change = move |_| {
        agreed.set(false);
        error.set(None);
    };
    let save = move || {
        let Some(server_id) = filled(id).filter(|s| valid_id(s)) else {
            return error.set(Some(tr!("front.federation.idHint")));
        };
        let Some(destination) = target.get_untracked() else {
            return error.set(Some(tr!("front.federation.hint")));
        };
        if !agreed.get_untracked() {
            return error.set(Some(tr!("front.federation.agree")));
        }
        let draft = Registration {
            display_name: filled(name).unwrap_or_else(|| server_id.clone()),
            server_id,
            transport: "streamable_http",
            url: format!("{destination}/mcp"),
        };
        busy.set(true);
        error.set(None);
        leptos::task::spawn_local(async move {
            let result = connect(draft).await;
            if !read.state.is_disposed() {
                read.again();
            }
            if busy.is_disposed() {
                return;
            }
            busy.set(false);
            match result {
                Ok(()) => {
                    open.set(false);
                    notices.done(tr!("front.federation.connected"));
                }
                Err(why) => {
                    agreed.set(false);
                    error.set(Some(why));
                }
            }
        });
    };
    view! {
        <Form title=tr!("front.federation.add") save=tr!("front.federation.connect") open=open busy=busy on_save=save>
            <fieldset disabled=busy>
                <div on:input=change>
                    <Field label=tr!("front.federation.id") value=id autofocus=true />
                    <Field label=tr!("forms.field.name") value=name />
                    <Field label=tr!("front.federation.origin") value=address complete="off" />
                </div>
                <p class="po-hint">{tr!("front.federation.hint")}</p>
                <p>{tr!("front.federation.scope")}</p>
                {move ||target.get().map(|origin|view! {
                    <p><bdi>{format!("{origin}/mcp")}</bdi></p>
                    <label>
                        <input type="checkbox" prop:checked=agreed on:change=move |e|agreed.set(event_target_checked(&e)) />
                        " "{tr!("front.federation.agree")}
                    </label>
                })}
                {move ||error.get().map(|why|view!{<p role="alert">{why}</p>})}
            </fieldset>
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn registration_only_contains_the_reviewed_http_fields() {
        let draft = Registration {
            server_id: "local-proof".into(),
            display_name: "Fixture".into(),
            transport: "streamable_http",
            url: "http://127.0.0.1:7654/mcp".into(),
        };
        assert_eq!(
            serde_json::to_value(&draft).unwrap(),
            serde_json::json!({
                "server_id":"local-proof","display_name":"Fixture",
                "transport":"streamable_http","url":"http://127.0.0.1:7654/mcp"
            })
        );
        let mut saved = op::Server {
            id: draft.server_id.clone(),
            display_name: draft.display_name.clone(),
            transport_type: draft.transport.into(),
            status: "connected".into(),
            tool_count: 0,
        };
        assert!(draft.confirms(&saved));
        saved.status = "disconnected".into();
        assert!(!draft.confirms(&saved));
        assert!(valid_id("local-proof"));
        assert!(!valid_id("project::tool"));
        assert!(!valid_id("../other"));
    }
}
