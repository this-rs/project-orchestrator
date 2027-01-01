//! To plug one in: one says how it is reached, as its documentation does, and what it has to know.

use std::collections::BTreeMap;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::tool_servers::{Reached, ToPlugIn, ToolServer};

use super::reached::{Unread, read, spoken, with};
use super::{SERVERS, way};
use crate::api;
use crate::pages::parts::filled;
use crate::pages::projects::slug_of;
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, TextArea, icon, use_notices};

/// One of the values that it has to know: a variable, or a header.
#[derive(Clone, Copy)]
struct Pair {
    key: u32,
    name: RwSignal<String>,
    value: RwSignal<String>,
}

fn why(it: Unread) -> String {
    match it {
        Unread::Nothing => tr!("front.mcp.unread.nothing"),
        Unread::Broken => tr!("front.mcp.unread.broken"),
        Unread::NoServer => tr!("front.mcp.unread.noServer"),
        Unread::Several => tr!("front.mcp.unread.several"),
    }
}

#[component]
pub fn Plug(open: RwSignal<bool>, on_made: Callback<String>) -> impl IntoView {
    let notices = use_notices();
    let text = || RwSignal::new(String::new());
    let (reached, name, id, wire) = (text(), text(), text(), text());
    let (unread, unnamed) = (RwSignal::new(None), RwSignal::new(None));
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let pairs = RwSignal::new(Vec::<Pair>::new());
    let next = StoredValue::new(0_u32);
    let new = move |name: &str, value: &str| {
        let key = next.get_value();
        next.set_value(key + 1);
        Pair {
            key,
            name: RwSignal::new(name.to_string()),
            value: RwSignal::new(value.to_string()),
        }
    };
    let understood = Memo::new(move |_| read(&reached.read()));
    // What a block says of it is filled, and stays to be changed: a name that one wrote is left.
    Effect::new(move |_| {
        let Ok(it) = understood.get() else { return };
        if let Some(said) = it.name.filter(|_| name.with_untracked(|it| it.is_empty())) {
            name.set(said);
        }
        if !it.values.is_empty() {
            let all = it.values.iter().map(|(name, value)| new(name, value));
            pairs.set(all.collect());
        }
        let is_sse = matches!(it.reached, Reached::Sse { .. });
        wire.set(if is_sse { "sse" } else { "streamable_http" }.to_string());
    });
    // Its name for the assistants follows the one that one reads, until one writes another.
    let named = move || {
        let said = id.read().trim().to_string();
        match said.is_empty() {
            true => slug_of(&name.read()),
            false => said,
        }
    };
    let is_address = Memo::new(move |_| {
        let it = understood.read();
        it.as_ref()
            .is_ok_and(|it| !matches!(it.reached, Reached::Stdio { .. }))
    });
    let says = move || {
        let it = understood.get().ok()?;
        Some(match it.reached {
            Reached::Stdio { command, args, .. } => {
                let args = args.into_iter();
                let args = args.map(|it| view! { <code dir="ltr">{it}</code> });
                let args = args.collect_view();
                view! { <p class="po-hint po-mcp-read">{tr!("front.mcp.program")}<code dir="ltr">{command}</code>{args}</p> }
                    .into_any()
            }
            _ => view! { <p class="po-hint">{tr!("front.mcp.address")}</p> }.into_any(),
        })
    };
    let ways = ["streamable_http", "sse"].map(|it| Choice::new(it, way(it)));
    let ways = ways.to_vec();
    let save = move || {
        let it = match understood.get_untracked() {
            Ok(it) => it,
            Err(it) => return unread.set(Some(why(it))),
        };
        let server_id = untrack(named);
        if server_id.is_empty() {
            return unnamed.set(Some(tr!("front.mcp.noName")));
        }
        let all = pairs.get_untracked().into_iter();
        let all = all.filter_map(|it| Some((filled(it.name)?, it.value.get_untracked())));
        let values: BTreeMap<_, _> = all.collect();
        let as_sse = wire.with_untracked(|it| it == "sse");
        let with = ToPlugIn {
            display_name: filled(name).unwrap_or_else(|| server_id.clone()),
            server_id,
            reached: spoken(with(it.reached, values), as_sse),
        };
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            match api::write::<ToolServer>(Method::POST, SERVERS, &with).await {
                Ok(it) => {
                    notices.done(tr!("mcpFederation.connect.connected", id = it.display_name));
                    open.try_set(false);
                    on_made.try_run(it.id);
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    let row = move |it: Pair| {
        let away = move |_| pairs.update(|all| all.retain(|one| one.key != it.key));
        view! {
            <div class="po-mcp-pair">
                <Field label=tr!("front.mcp.valueName") value=it.name hint="GITHUB_TOKEN" />
                <Field label=tr!("front.mcp.value") value=it.value kind="password" complete="off" />
                <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--icone" on:click=away
                    aria-label=move || tr!("front.mcp.removeValue", name = it.name.get())>{icon(lu::LuX)}</button>
            </div>
        }
    };
    let values = move || match is_address.get() {
        true => tr!("mcpFederation.connect.headers"),
        false => tr!("mcpFederation.connect.env"),
    };
    view! {
        <Form title=tr!("mcpFederation.connect.title") save=tr!("mcpFederation.connect.submit") open=open busy=busy on_save=save>
            <TextArea label=tr!("front.mcp.how") value=reached error=unread rows=3 autofocus=true
                hint="npx -y @modelcontextprotocol/server-everything" />
            <p class="po-hint">{tr!("front.mcp.howSays")}</p>
            {says}
            <Show when=move || is_address.get()>
                <Select label=tr!("front.mcp.speaks") choices=ways.clone() value=wire titled=true />
            </Show>
            <div class="po-form-pair">
                <Field label=tr!("mcpFederation.connect.displayName") value=name error=unnamed />
                <Field label=tr!("front.mcp.id") value=id hint=Signal::derive(named).get_untracked() />
            </div>
            <p class="po-hint">{move || {
                let id = named();
                let id = if id.is_empty() { "…".to_string() } else { id };
                tr!("front.mcp.idSays", id = id)
            }}</p>
            <fieldset class="po-mcp-values">
                <legend>{values}</legend>
                <For each=move || pairs.get() key=|it| it.key children=row />
                <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| pairs.update(|all| all.push(new("", "")))>
                    {icon(lu::LuPlus)}{tr!("front.mcp.addValue")}
                </button>
                <p class="po-hint">{tr!("front.mcp.kept")}</p>
            </fieldset>
            {move || busy.get().then(|| view! { <p class="po-hint" role="status">{tr!("front.mcp.takesTime")}</p> })}
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur po-mcp-why" role="alert">{why}</p> })}
        </Form>
    }
}
