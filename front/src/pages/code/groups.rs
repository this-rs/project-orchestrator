//! What holds together in the code: the files that lean on one another more than on the rest, and the functions that are
//! called one after the other.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use po_contract::code::{
    Communities, Community, EntryPoint, EntryPoints, OfProject, Process, ProcessStep, ProcessSteps,
    Processes, function_of,
};
use po_contract::events::EntityType;

use super::{FileRow, Of, code, file_at, inside, split};
use crate::api::{self, with_query};
use crate::live;
use crate::pages::operations::show;
use crate::reading::reading;
use crate::shell::Here;
use crate::ui::{Empty, Fact, ListGroup, Rows, Section, icon, use_notices};
use crate::{tr, trn};

/// The smallest group that is one.
const SMALLEST: &str = "3";
/// How many functions that begin something are there.
const ENTRIES: &str = "20";

/// Asks the server to look at the project again, and says how it went.
fn looks_again(
    of: &Of,
    what: &'static str,
    done: String,
    again: impl Fn() + Copy + 'static,
) -> (RwSignal<bool>, impl Fn() + Clone + 'static) {
    let (notices, busy) = (use_notices(), RwSignal::new(false));
    let slug = of.slug.clone();
    let run = move || {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        let (slug, done) = (slug.clone(), done.clone());
        leptos::task::spawn_local(async move {
            let of = OfProject {
                project_slug: &slug,
            };
            match api::change(Method::POST, what, Some(&of)).await {
                Ok(()) => notices.done(done),
                Err(why) => notices.failed(why.said()),
            }
            if busy.try_set(false).is_none() {
                again();
            }
        });
    };
    (busy, run)
}

#[component]
pub fn Groups(of: Of) -> impl IntoView {
    let live = live::using();
    let kept = StoredValue::new(of.clone());
    let at = move |what: &str, more: &[(&str, Option<&str>)]| {
        let slug = kept.get_value().slug;
        let query: Vec<_> = [("project_slug", Some(&*slug))]
            .into_iter()
            .chain(more.iter().copied())
            .collect();
        with_query(&format!("/api/code/{what}"), &query)
    };
    let communities = reading(move || {
        live.follow(EntityType::Project);
        let at = at("communities", &[("min_size", Some(SMALLEST))]);
        async move { api::get::<Communities>(&at).await }
    });
    let processes = reading(move || {
        live.follow(EntityType::Project);
        let at = at("processes", &[]);
        async move { api::get::<Processes>(&at).await }
    });
    let entries = reading(move || {
        live.follow(EntityType::Project);
        let at = at("entry-points", &[("limit", Some(ENTRIES))]);
        async move { api::get::<EntryPoints>(&at).await }
    });
    let measured = move || communities.again();
    let (measures, measure) = looks_again(
        &of,
        "/api/code/communities/enrich",
        tr!("front.code.measured"),
        measured,
    );
    let traced = move || {
        processes.again();
        entries.again();
    };
    let (traces, trace) = looks_again(
        &of,
        "/api/code/processes/detect",
        tr!("code.processes.detectDone"),
        traced,
    );

    let groups = show(communities, move |it| {
        if it.communities.is_empty() {
            return view! { <Empty title=tr!("code.communities.none") says=tr!("front.code.syncFirst") /> }.into_any();
        }
        let one = move |(n, it): (usize, Community)| {
            let named = Some(it.label.trim().to_string()).filter(|it| !it.is_empty());
            let title = named.unwrap_or_else(|| tr!("code.communities.community", n = n + 1));
            let others = it.size.saturating_sub(it.key_files.len());
            let files = it.key_files.into_iter();
            let files = files.map(|path| view! { <FileRow of=kept.get_value() path=path /> });
            let files = files.collect_view();
            view! { <ListGroup title=title count=it.size open=Signal::stored(n == 0)>
                {files}
                {(others > 0).then(|| view! { <li class="po-code-more">{tr!("code.common.more", n = others)}</li> })}
            </ListGroup> }
        };
        let all = it.communities.into_iter().enumerate();
        let all = all.map(one).collect_view();
        view! { <div class="po-code-groups">{all}</div> }.into_any()
    });
    let flows = show(processes, move |it| {
        if it.processes.is_empty() {
            return view! { <Empty title=tr!("code.processes.noProcesses") says=tr!("code.processes.noProcessesDescription") /> }.into_any();
        }
        let one = |it: Process| view! { <Flow it=it of=kept.get_value() /> };
        let all = it.processes.into_iter().map(one).collect_view();
        view! { <ul class="po-code-flows">{all}</ul> }.into_any()
    });
    let begins = show(entries, move |it| {
        if it.entry_points.is_empty() {
            return view! { <p class="po-hint">{tr!("code.processes.noEntryPoints")}</p> }
                .into_any();
        }
        let one = |it: EntryPoint| {
            let calls = trn!(
                "front.code.calls.one",
                "front.code.calls.other",
                it.out_degree
            );
            view! {
                <FileRow of=kept.get_value() path=it.file_path facts=ViewFnOnce::from(move || view! {
                    {code(it.name)}<Fact drawing=lu::LuArrowUpFromLine says=calls />
                }) />
            }
        };
        let rows = it.entry_points.into_iter().map(one).collect_view();
        view! { <Rows label=tr!("code.processes.entryPoints")>{rows}</Rows> }.into_any()
    });
    view! {
        <Section title=tr!("code.communities.title") says=tr!("front.code.groupsSays")
            action=ViewFnOnce::from(move || view! {
                <button type="button" class="vw-bouton vw-bouton--petit" disabled=measures on:click=move |_| measure()>
                    {icon(lu::LuRefreshCw)}{tr!("front.code.measure")}</button>
            })>{groups}</Section>
        <Section title=tr!("code.processes.detected") says=tr!("code.processes.detectedDescription")
            action=ViewFnOnce::from(move || view! {
                <button type="button" class="vw-bouton vw-bouton--petit" disabled=traces on:click=move |_| trace()>
                    {icon(lu::LuRoute)}{tr!("code.processes.detect")}</button>
            })>{flows}</Section>
        <Section title=tr!("code.processes.entryPoints") says=tr!("code.processes.entryPointsDescription")>{begins}</Section>
    }
}

/// Functions that call one another. What is done step by step is read when one opens it.
#[component]
fn Flow(it: Process, of: Of) -> impl IntoView {
    let details = NodeRef::<html::Details>::new();
    let is_open = RwSignal::new(false);
    let toggled = move |_| {
        if let Some(it) = details.get_untracked() {
            is_open.set(it.open());
        }
    };
    // Many begin with functions of one name: where each goes, and the file it begins in, tell them apart.
    let title = match (function_of(&it.entry_point), function_of(&it.terminal)) {
        (Some((path, begins)), Some((_, ends))) => {
            let file = split(inside(path, &of.root)).0.to_string();
            let (begins, ends) = (begins.to_string(), ends.to_string());
            view! { {code(begins)}{icon(lu::LuArrowRight)}{code(ends)}<small>{file}</small> }
                .into_any()
        }
        _ => {
            let named = Some(it.label.trim()).filter(|it| !it.is_empty());
            named.unwrap_or(&it.id).to_string().into_any()
        }
    };
    let count = trn!(
        "code.counts.step.one",
        "code.counts.step.other",
        it.step_count
    );
    let (id, of) = (StoredValue::new(it.id), StoredValue::new(of));
    view! {
        <li><details node_ref=details on:toggle=toggled>
            <summary>{icon(lu::LuChevronRight)}<span class="po-code-flow" dir="ltr">{title}</span><small>{count}</small></summary>
            {move || is_open.get().then(|| view! { <Steps id=id.get_value() of=of.get_value() /> })}
        </details></li>
    }
}

#[component]
fn Steps(id: String, of: Of) -> impl IntoView {
    let here = Here::using();
    let read = reading(move || {
        let at = with_query("/api/code/processes/detail", &[("process_id", Some(&*id))]);
        async move { api::get::<ProcessSteps>(&at).await }
    });
    let of = StoredValue::new(of);
    show(read, move |it| {
        let mut steps = it.steps;
        if steps.is_empty() {
            return view! { <p class="po-hint">{tr!("code.processes.noSteps")}</p> }.into_any();
        }
        steps.sort_by_key(|it| it.order);
        let one = |it: ProcessStep| {
            let of = of.get_value();
            let name = split(inside(&it.file_path, &of.root)).0.to_string();
            let href = move || file_at(here, &of.slug, &it.file_path);
            view! { <li>{code(it.name)}<a class="po-link" href=href dir="ltr">{name}</a></li> }
        };
        view! { <ol class="po-code-steps">{steps.into_iter().map(one).collect_view()}</ol> }
            .into_any()
    })
}
