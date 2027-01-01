//! The tool servers of others: which are plugged in, whether they answer, what their tools do, and which ones an assistant
//! may call.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::tool_servers::{Circuit, Plugged, ToolServer, TriedAgain};

use self::one::One;
use self::plug::Plug;
use super::operations::show;
use super::parts::takes_away;
use crate::api::{self, encoded};
use crate::nav::{self, Concept};
use crate::reading::{again_every, reading};
use crate::shell::Here;
use crate::ui::{
    Action, Empty, Explained, Fact, Notices, Page, RelativeTime, Row, RowMenu, Rows, Tone, icon,
    use_notices,
};
use crate::{tr, trn};

mod one;
mod plug;
mod reached;

const SERVERS: &str = "/api/mcp-federation/servers";
/// The server says no event of them.
const EVERY_MS: u32 = 10_000;

fn at(id: &str) -> String {
    format!("{SERVERS}/{}", encoded(id))
}

/// The page of one of them.
fn page_of(here: Here, id: &str) -> String {
    let page = Concept::McpFederation.at(&here.slug.read());
    format!("{page}?server={}", encoded(id))
}

fn stands(status: Plugged) -> (Tone, String) {
    match status {
        Plugged::Connected => (Tone::Success, tr!("mcpFederation.status.connected")),
        Plugged::Disconnected => (Tone::Neutral, tr!("mcpFederation.status.disconnected")),
        Plugged::Error => (Tone::Danger, tr!("mcpFederation.status.error")),
        Plugged::Reconnecting => (Tone::Progress, tr!("mcpFederation.status.reconnecting")),
    }
}

/// How one speaks to it: names of products, that are not translated.
fn way(transport: &str) -> String {
    match transport {
        "stdio" => "stdio".to_string(),
        "sse" => "SSE".to_string(),
        "streamable_http" => "HTTP".to_string(),
        other => other.to_string(),
    }
}

/// What is wrong with the calls. None: they go through.
fn stopped(circuit: Circuit) -> Option<(Tone, String, String)> {
    let state = |state: String| tr!("mcpFederation.circuit.state", state = state.to_lowercase());
    match circuit {
        Circuit::Closed => None,
        Circuit::Open => Some((
            Tone::Danger,
            state(tr!("mcpFederation.circuit.open")),
            tr!("mcpFederation.circuit.openHelp"),
        )),
        Circuit::HalfOpen => Some((
            Tone::Warning,
            state(tr!("mcpFederation.circuit.half_open")),
            tr!("mcpFederation.circuit.halfOpenHelp"),
        )),
    }
}

fn how_many(tools: usize) -> String {
    trn!(
        "mcpFederation.page.toolOne",
        "mcpFederation.page.toolMany",
        tools
    )
}

/// Plugs it in again the way it was, or tries those of its tools that only read. Said when it is done: a server may take a
/// while to answer.
#[derive(Clone, Copy, PartialEq)]
enum Does {
    PlugsAgain,
    Tries,
}

fn does(notices: Notices, it: Does, id: String, busy: RwSignal<bool>, again: Callback<()>) {
    if busy.get_untracked() {
        return;
    }
    busy.set(true);
    leptos::task::spawn_local(async move {
        let what = match it {
            Does::PlugsAgain => "reconnect",
            Does::Tries => "probe",
        };
        let (at, nothing) = (format!("{}/{what}", at(&id)), serde_json::json!({}));
        let done = match it {
            Does::PlugsAgain => api::change(Method::POST, &at, Some(&nothing))
                .await
                .map(|()| tr!("front.mcp.pluggedAgain")),
            Does::Tries => api::write::<TriedAgain>(Method::POST, &at, &nothing)
                .await
                .map(|it| tr!("front.mcp.tried", n = it.probed, total = it.total)),
        };
        match done {
            Ok(says) => notices.done(says),
            Err(why) => notices.failed(why.said()),
        }
        busy.try_set(false);
        again.try_run(());
    });
}

/// What one does of it: it is plugged in again when it is not, and its tools are tried when it is.
fn may(
    notices: Notices,
    it: &ToolServer,
    busy: RwSignal<bool>,
    again: Callback<()>,
    gone: Callback<()>,
) -> Vec<Action> {
    let (id, name) = (it.id.clone(), it.display_name.clone());
    let what = match it.status {
        Plugged::Connected => (
            Does::Tries,
            tr!("mcpFederation.detail.probe"),
            lu::LuScanLine,
        ),
        _ => (
            Does::PlugsAgain,
            tr!("mcpFederation.page.reconnect"),
            lu::LuRefreshCw,
        ),
    };
    let first = {
        let id = id.clone();
        move || does(notices, what.0, id.clone(), busy, again)
    };
    let done = tr!("mcpFederation.page.disconnected", name = name);
    let away = move || takes_away(notices, at(&id), done.clone(), gone);
    vec![
        Action::new(what.1, what.2, first),
        Action::new(tr!("mcpFederation.page.disconnect"), lu::LuUnplug, away).once_sure(
            tr!("mcpFederation.page.disconnectTitle", name = name),
            tr!(
                "mcpFederation.page.disconnectDescription",
                count = it.tool_count
            ),
        ),
    ]
}

#[component]
pub fn McpFederation() -> impl IntoView {
    let asked = use_query_map();
    let one = Memo::new(move |_| asked.read().get("server"));
    move || match one.get() {
        Some(id) => view! { <One id=id /> }.into_any(),
        None => view! { <All /> }.into_any(),
    }
}

#[component]
fn All() -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let all = reading(|| async { api::get::<Vec<ToolServer>>(SERVERS).await });
    let again = Callback::new(move |()| all.again());
    again_every(EVERY_MS, move || all.again());
    let open = RwSignal::new(false);
    let plug = move || {
        view! {
            <button type="button" class="vw-bouton" on:click=move |_| open.set(true)>
                {icon(lu::LuPlus)}{tr!("mcpFederation.page.connectServer")}
            </button>
        }
    };
    let row = move |it: ToolServer| {
        let busy = RwSignal::new(false);
        let can = may(notices, &it, busy, again, again);
        let href = {
            let id = it.id.clone();
            Signal::derive(move || Some(page_of(here, &id)))
        };
        let (tone, status) = stands(it.status);
        let circuit = stopped(it.circuit_breaker_state);
        let edge = match (&circuit, it.status) {
            (Some((tone, ..)), _) => *tone,
            (None, Plugged::Error | Plugged::Reconnecting) => tone,
            _ => Tone::Neutral,
        };
        let is_in = it.status == Plugged::Connected;
        let since = it.connected_at.timestamp_millis();
        let (name, id) = (it.display_name.clone(), it.id.clone());
        let named = (id != name).then(|| view! { <code dir="ltr">{id}</code> });
        let facts = move || {
            view! {
                <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{status}</span>
                {move || busy.get().then(|| view! { <Fact says=tr!("front.mcp.waits") /> })}
                {circuit.map(|(tone, says, _)| view! { <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</span> })}
                <Fact drawing=lu::LuWrench says=how_many(it.tool_count) />
                <Fact says=way(&it.transport_type) />{named}
            }
        };
        let menu = {
            let name = name.clone();
            move || view! { <RowMenu of=name actions=can /> }
        };
        view! {
            <Row title=name href=MaybeProp::derive(move || href.get()) tone=Signal::stored(edge)
                trailing=ViewFnOnce::from(move || is_in.then(|| view! { <RelativeTime ms=since /> }))
                facts=ViewFnOnce::from(facts) menu=ViewFnOnce::from(menu) />
        }
    };
    let body = show(all, move |all| {
        if all.is_empty() {
            return view! {
                <Empty title=tr!("mcpFederation.page.emptyTitle") says=tr!("mcpFederation.page.emptyDescription") action=ViewFnOnce::from(plug) />
            }
            .into_any();
        }
        let rows = all.into_iter().map(row).collect_view();
        view! { <Rows label=tr!("mcpFederation.page.listAria")>{rows}</Rows> }.into_any()
    });
    let made = Callback::new(move |id: String| {
        // One looks at what it brings.
        let to = untrack(|| page_of(here, &id));
        here.go.try_with_value(|go| go(nav::within(&to)));
    });
    view! {
        <Page title=Concept::McpFederation.name() says=tr!("nomenclature.mcpFederation.description") action=ViewFnOnce::from(plug)
            under=ViewFnOnce::from(|| view! {
                <Explained key="mcpFederation" what=tr!("nomenclature.mcpFederation.what") why=tr!("nomenclature.mcpFederation.why")
                    different=tr!("nomenclature.mcpFederation.different") />
            })>
            {body}
        </Page>
        <Show when=move || open.get()><Plug open=open on_made=made /></Show>
    }
}
