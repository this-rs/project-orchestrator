//! One tool server: whether its calls go through, and what each of its tools does.

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::tool_servers::{Does, Plugged, Refusal, ServedTool, ToolServer};

use super::{EVERY_MS, at, how_many, may, stands, stopped, way};
use crate::api;
use crate::nav::{self, Concept};
use crate::pages::operations::show;
use crate::reading::{Reading, again_every, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{
    Empty, Fact, Gauge, Gauges, ListGroup, Page, RelativeTime, Row, RowMenu, Section, Tone, icon,
    percent, use_notices,
};

/// Those of PO that look like a tool: more than this says nothing.
const ALIKE: usize = 3;

fn category(it: Does) -> (Tone, String) {
    match it {
        Does::Query => (Tone::Progress, tr!("mcpFederation.categories.query")),
        Does::Search => (Tone::Progress, tr!("mcpFederation.categories.search")),
        Does::Create => (Tone::Success, tr!("mcpFederation.categories.create")),
        Does::Mutation => (Tone::Warning, tr!("mcpFederation.categories.mutation")),
        Does::Delete => (Tone::Danger, tr!("mcpFederation.categories.delete")),
        Does::Unknown => (Tone::Neutral, tr!("mcpFederation.categories.unknown")),
    }
}

/// Why an assistant that calls them is refused, and what would let it.
fn refused(it: Refusal) -> String {
    match it {
        Refusal::AllowMutations => tr!("front.mcp.refusedChanges"),
        Refusal::AllowedServers => tr!("front.mcp.refusedServer"),
        Refusal::Other => String::new(),
    }
}

#[component]
pub fn One(#[prop(into)] id: String) -> impl IntoView {
    let id = StoredValue::new(id);
    let server = reading(move || {
        let at = id.with_value(|id| at(id));
        async move { api::get::<ToolServer>(&at).await }
    });
    let tools = reading(move || {
        let at = id.with_value(|id| format!("{}/tools", at(id)));
        async move { api::get::<Vec<ServedTool>>(&at).await }
    });
    let again = Callback::new(move |()| {
        server.again();
        tools.again();
    });
    // Its numbers move with each call; its tools, only when it is plugged in or tried again.
    again_every(EVERY_MS, move || server.again());
    show(server, move |it| {
        view! { <Known it=it tools=tools again=again /> }.into_any()
    })
}

#[component]
fn Known(it: ToolServer, tools: Reading<Vec<ServedTool>>, again: Callback<()>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let back = move || Concept::McpFederation.at(&here.slug.read());
    let gone = Callback::new(move |()| {
        let to = untrack(back);
        here.go.try_with_value(|go| go(nav::within(&to)));
    });
    let busy = RwSignal::new(false);
    let can = may(notices, &it, busy, again, gone);
    let (tone, status) = stands(it.status);
    let is_in = it.status == Plugged::Connected;

    let calls = &it.stats;
    let ms = |ms: u64| format!("{ms} ms");
    let slow = calls.latency_p95.map(ms);
    let slow = slow.map(|_| {
        let p95 = calls.latency_p95.unwrap_or_default();
        tr!("mcpFederation.detail.medianP95", p95 = p95)
    });
    let rate = calls.error_rate.clamp(0.0, 1.0);
    let numbers = vec![
        Gauge {
            name: tr!("mcpFederation.detail.calls"),
            says: calls.call_count.to_string().into_any(),
            level: None,
            means: String::new(),
        },
        Gauge {
            name: tr!("mcpFederation.detail.errors"),
            says: calls.error_count.to_string().into_any(),
            level: None,
            means: match calls.call_count {
                0 => String::new(),
                _ => format!(
                    "{} {}",
                    percent(rate),
                    tr!("mcpFederation.detail.errorsOfCalls")
                ),
            },
        },
        Gauge {
            name: tr!("mcpFederation.detail.latency"),
            says: calls
                .latency_p50
                .map_or_else(|| "–".to_string(), ms)
                .into_any(),
            level: None,
            means: slow.unwrap_or_default(),
        },
    ];
    let last = calls.last_call_at.map(|it| it.timestamp_millis());
    let last = last.map(|ms| {
        view! { <span class="po-fact">{tr!("mcpFederation.detail.lastCall")}" "<RelativeTime ms=ms /></span> }
    });
    let failed = calls.last_error.clone().map(|says| {
        view! {
            <div class="po-mcp-failed"><strong>{tr!("mcpFederation.detail.lastError")}</strong><p dir="auto">{says}</p></div>
        }
    });
    let circuit = stopped(it.circuit_breaker_state).map(|(tone, says, help)| {
        view! { <p class=format!("po-status {}", tone.class())>{icon(tone.icon())}{format!("{says} : {help}")}</p> }
    });
    let itself = it
        .server_name
        .clone()
        .filter(|name| *name != it.display_name);
    let itself = itself.map(|name| view! { <Fact says=name /> });
    let list = show(tools, move |all: Vec<ServedTool>| {
        if all.is_empty() {
            return match is_in {
                true => view! {
                    <Empty title=tr!("mcpFederation.detail.noTools") says=tr!("mcpFederation.detail.noToolsHint") />
                }
                .into_any(),
                false => ().into_any(),
            };
        }
        let mut groups: Vec<(Option<Refusal>, Vec<ServedTool>)> = Vec::new();
        for tool in all {
            match groups.iter_mut().find(|it| it.0 == tool.refused_by) {
                Some(group) => group.1.push(tool),
                None => groups.push((tool.refused_by, vec![tool])),
            }
        }
        // Those that one can call, first.
        groups.sort_by_key(|it| it.0.is_some());
        let group = |(refusal, all): (Option<Refusal>, Vec<ServedTool>)| {
            let title = match refusal {
                None => tr!("front.mcp.canCall"),
                Some(_) => tr!("front.mcp.cannotCall"),
            };
            let n = all.len();
            let rows = all.into_iter().map(tool).collect_view();
            view! {
                <ListGroup title=title count=n>{rows}</ListGroup>
                {refusal.map(|it| view! { <p class="po-hint">{refused(it)}</p> })}
            }
        };
        groups.into_iter().map(group).collect_view().into_any()
    });
    let first = StoredValue::new(can.first().cloned());
    let name = it.display_name.clone();
    let actions = move || {
        let again = first.get_value().filter(|_| !is_in);
        let again = again.map(|it| {
            view! {
                <button type="button" class="vw-bouton" disabled=busy on:click=move |_| it.run.run(())>
                    {icon(lu::LuRefreshCw)}{tr!("mcpFederation.page.reconnect")}
                </button>
            }
        });
        view! {
            <div class="po-page-does">
                <a class="vw-bouton vw-bouton--fantome" href=back>{icon(lu::LuArrowLeft)}{Concept::McpFederation.name()}</a>
                {again}
                <RowMenu of=name actions=can />
            </div>
        }
    };
    view! {
        <Page title=it.display_name.clone() action=ViewFnOnce::from(actions)>
            <p class="po-place-facts">
                <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{status}</span>
                {move || busy.get().then(|| view! { <Fact says=tr!("front.mcp.waits") /> })}
                <Fact drawing=lu::LuWrench says=how_many(it.tool_count) /><Fact says=way(&it.transport_type) />
                <code dir="ltr">{it.id.clone()}</code>{itself}{last}
            </p>
            {circuit}
            {(!is_in).then(|| view! { <p class="po-hint">{tr!("front.mcp.out")}</p> })}
            {is_in.then(|| view! { <div class="po-numbers"><Gauges all=numbers /></div> })}
            {failed}
            <Section title=tr!("mcpFederation.detail.discovered")>{list}</Section>
        </Page>
    }
}

fn tool(it: ServedTool) -> impl IntoView {
    let (tone, does) = category(it.category);
    let takes = it.takes();
    let takes = (!takes.is_empty()).then(|| {
        let names = takes.iter().map(|(name, needed)| match needed {
            true => format!("{name}*"),
            false => name.clone(),
        });
        let names = names.collect::<Vec<_>>().join(", ");
        view! { <Fact drawing=lu::LuBraces title=tr!("front.mcp.takes") says=names /> }
    });
    // It was tried with nothing: one that needs something could only refuse.
    let needs = it.takes().iter().any(|(_, needed)| *needed);
    let tried = it.profile.filter(|it| match it.response_shape.as_str() {
        "not_probed" => false,
        "error" => !needs,
        _ => true,
    });
    let answers = tried.as_ref().map(|it| match it.response_shape.as_str() {
        "error" => view! { <Fact says=tr!("front.mcp.triedInVain") /> },
        shape => {
            let shape = match shape {
                "object" => tr!("front.mcp.shape.object"),
                "array" => tr!("front.mcp.shape.array"),
                _ => tr!("front.mcp.shape.scalar"),
            };
            view! { <Fact says=tr!("mcpFederation.detail.returns", shape = shape) /> }
        }
    });
    let ms = tried.map(|it| format!("{} ms", it.latency_ms));
    let alike = it.similar_internal.iter().take(ALIKE);
    let alike = alike.map(|(name, near)| format!("{name} ({})", percent(f64::from(*near))));
    let alike = alike.collect::<Vec<_>>().join(", ");
    let alike = (!alike.is_empty()).then(|| {
        view! { <Fact drawing=lu::LuEqualApproximately title=tr!("front.mcp.alike") says=alike /> }
    });
    view! {
        <Row title=it.name says=it.description
            trailing=ViewFnOnce::from(move || ms)
            facts=ViewFnOnce::from(move || view! {
                <span class=format!("po-status {}", tone.class())>{does}</span>{takes}{answers}{alike}
            }) />
    }
}
