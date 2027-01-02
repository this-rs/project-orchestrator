//! What a conversation belongs to: the plans and the tasks that it is linked to, one more, or one less.

use gloo_net::http::Method;
use gloo_timers::future::TimeoutFuture;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{Associate, ConversationSeen, Subject};
use uuid::Uuid;

use super::at;
use super::namer::{Seen, SeenPage};
use crate::api::{self, with_query};
use crate::shell::Here;
use crate::tr;
use crate::ui::{RowsToCome, Sheet, icon, stands, things, use_notices};

/// One waits for the next letter so long before one asks, in milliseconds.
const BETWEEN: u32 = 200;
const AT_ONCE: &str = "20";

/// As the route has them.
fn on_the_wire(kind: &str) -> &'static str {
    match kind {
        "plan" => "Plan",
        _ => "Task",
    }
}

#[component]
pub fn Attach(
    id: Uuid,
    it: Memo<Option<ConversationSeen>>,
    open: RwSignal<bool>,
    /// What it belongs to changed.
    on_change: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let close = Callback::new(move |()| open.set(false));
    let (text, busy) = (RwSignal::new(String::new()), RwSignal::new(None::<Uuid>));
    let found = RwSignal::new(None::<Result<Vec<Seen>, String>>);
    let count = StoredValue::new(0u32);
    Effect::new(move |before: Option<()>| {
        let (said, slug) = (text.get(), here.slug.get());
        count.update_value(|it| *it += 1);
        let now = count.get_value();
        leptos::task::spawn_local(async move {
            if before.is_some() {
                TimeoutFuture::new(BETWEEN).await;
            }
            let is_last = move || count.try_get_value() == Some(now);
            if !is_last() {
                return;
            }
            let query = [
                ("q", Some(said.trim())),
                ("kinds", Some("plan,task")),
                ("limit", Some(AT_ONCE)),
                ("workspace_slug", Some(slug.as_str())),
            ];
            let read = api::get::<SeenPage>(&with_query("/api/refs/search", &query)).await;
            if is_last() {
                found.try_set(Some(read.map(|it| it.items).map_err(|why| why.said())));
            }
        });
    });
    let linked = Memo::new(move |_| {
        let it = it.read();
        let Some(it) = it.as_ref() else {
            return Vec::new();
        };
        let of = |kind: &'static str, all: &[Subject]| {
            all.iter()
                .map(|it| (kind, it.id, it.title.clone()))
                .collect::<Vec<_>>()
        };
        let mut all = of("plan", &it.linked_plans);
        all.extend(of("task", &it.linked_tasks));
        all
    });
    let changes = move |kind: String, one: Uuid, name: String, adds: bool| {
        if busy.get_untracked().is_some() {
            return;
        }
        busy.set(Some(one));
        leptos::task::spawn_local(async move {
            let (kind, path) = (on_the_wire(&kind), format!("{}/associate", at(id)));
            let done = match adds {
                true => {
                    let with = Associate {
                        entity_type: kind,
                        entity_id: one,
                        source: "manual",
                    };
                    api::change(Method::POST, &path, Some(&with)).await
                }
                false => {
                    let path = format!("{path}/{kind}/{one}");
                    api::change(Method::DELETE, &path, None::<&()>).await
                }
            };
            busy.try_set(None);
            match done {
                Ok(()) => {
                    notices.done(match adds {
                        true => tr!("front.chat.attach.done", name = name),
                        false => tr!("front.chat.attach.undone", name = name),
                    });
                    on_change.run(());
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let one_linked = move |(kind, one, name): (&'static str, Uuid, String)| {
        let label = tr!("front.chat.attach.undo", name = name);
        let to = here.leads_to(kind, &one.to_string());
        let named = name.clone();
        view! {
            <li>
                {icon(things::drawing_of(kind))}<a href=move || to.get()><bdi>{name}</bdi></a>
                <button type="button" class="po-icon-button" aria-label=label.clone() title=label disabled=move || busy.read().is_some()
                    on:click=move |_| changes(kind.to_string(), one, named.clone(), false)>{icon(lu::LuUnlink)}</button>
            </li>
        }
    };
    let one_found = move |it: Seen| {
        let Ok(one) = Uuid::parse_str(&it.id) else {
            return None;
        };
        let is_there = Memo::new(move |_| linked.read().iter().any(|it| it.1 == one));
        let (kind, name) = (it.kind.clone(), it.label.clone());
        let where_it_is = [it.project.map(|it| it.name), it.subtitle];
        let where_it_is = where_it_is
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(" · ");
        let status = it.entity_status.map(|says| stands(&it.kind, &says));
        Some(view! {
            <li>
                <button type="button" disabled=move || is_there.get() || busy.read().is_some()
                    on:click=move |_| changes(kind.clone(), one, name.clone(), true)>
                    {icon(things::drawing_of(&it.kind))}
                    <span><bdi>{it.label}</bdi><small><bdi>{where_it_is}</bdi></small></span>
                    {status}
                    <Show when=move || is_there.get()>{icon(lu::LuCheck)}</Show>
                </button>
            </li>
        })
    };
    let all = move || {
        match found.get() {
        None => view! { <RowsToCome rows=3 /> }.into_any(),
        Some(Err(why)) => view! { <p class="vw-champ-erreur" role="alert">{why}</p> }.into_any(),
        Some(Ok(all)) if all.is_empty() => view! { <p class="po-low">{tr!("front.chat.attach.nothing")}</p> }.into_any(),
        Some(Ok(all)) => view! { <ul class="po-attach-found">{all.into_iter().map(one_found).collect_view()}</ul> }.into_any(),
    }
    };
    view! {
        <Show when=move || open.get()>
            <Sheet title=tr!("siteChat.attach.title") on_close=close actions=move || view! {
                <button type="button" class="vw-bouton" on:click=move |_| close.run(())>{tr!("ui.close")}</button>
            }>
                <div class="po-form po-attach">
                    <p class="po-low">{tr!("siteChat.attach.intro")}</p>
                    <Show when=move || !linked.read().is_empty()>
                        <ul class="po-attach-linked" aria-label=tr!("front.chat.attach.to")>
                            <For each=move || linked.get() key=|it| it.1 let(it)>{one_linked(it)}</For>
                        </ul>
                    </Show>
                    <input class="vw-champ-saisie" type="search" autofocus aria-label=tr!("front.chat.attach.search") placeholder=tr!("front.chat.attach.search")
                        prop:value=text on:input=move |event| text.set(event_target_value(&event)) />
                    {all}
                </div>
            </Sheet>
        </Show>
    }
}
