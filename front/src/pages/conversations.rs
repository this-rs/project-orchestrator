mod anchors;
use anchors::{Editor, Manage};

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{AnchorSeen, Anchored, AnchoredPage};
use po_contract::events::EntityType;
use uuid::Uuid;

use crate::api::{self, with_query};
use crate::live;
use crate::reading::{Answer, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Empty, Fact, RelativeTime, Row, Rows, RowsToCome, Section, Tone, TryAgain, icon};

/// The conversations about one thing.
#[component]
pub fn Conversations(
    /// `decision`, `note`, `task` or `plan` on the wire.
    of: &'static str,
    id: Uuid,
) -> impl IntoView {
    const AT_ONCE: usize = 20;
    let (here, live) = (Here::using(), live::using());
    let most = RwSignal::new(AT_ONCE);
    let editor = RwSignal::new(None::<Editor>);
    let page = reading(move || {
        live.follow(EntityType::ChatSession);
        let limit = most.get().min(100).to_string();
        let id = id.to_string();
        let query = [
            ("target_type", Some(of)),
            ("target_id", Some(&*id)),
            ("limit", Some(&*limit)),
        ];
        let at = with_query("/api/chat/anchored-sessions", &query);
        async move { api::get::<AnchoredPage>(&at).await }
    });
    let row = move |Anchored { session, anchor }: Anchored| {
        let selected = session.clone();
        let title = crate::chat::title_of(&session);
        let title = title.unwrap_or_else(|| tr!("anchors.linked.untitled"));
        let AnchorSeen { roles, state, .. } = anchor;
        let roles = roles
            .iter()
            .map(|it| role(it))
            .collect::<Vec<_>>()
            .join(" · ");
        let works = session.activity.is_some_and(|it| it.streaming);
        let ms = session.updated_at.timestamp_millis();
        let (tone, state) = anchor_state(&state);
        view! {
            <Row title=title href=here.leads_to("chat_session", &session.id.to_string())
                menu=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton vw-bouton--petit po-menu-button"
                        on:click=move |_| editor.set(Some(Editor::Session(selected.clone())))>
                        {tr!("front.anchorForm.manage")}
                    </button>
                })
                leading=ViewFnOnce::from(|| icon(lu::LuMessageSquare))
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
                facts=ViewFnOnce::from(move || view! {
                    {works.then(|| view! {
                        <span class=format!("po-status {}", Tone::Progress.class())>
                            {icon(Tone::Progress.icon())}{tr!("anchors.linked.active")}
                        </span>
                    })}
                    <Fact says=roles />
                    <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{state}</span>
                }) />
        }
    };
    view! {
        <Section title=tr!("anchors.linked.title") says=tr!("anchors.linked.description")
            action=ViewFnOnce::from(move || view! {
                <button type="button" class="vw-bouton vw-bouton--petit"
                    on:click=move |_| editor.set(Some(Editor::Choose))>
                    {tr!("front.anchorForm.link")}
                </button>
            })
            count=Signal::derive(move || page.ready().filter(|page| page.next_cursor.is_none()).map(|page| page.items.len()))>
            {move || match page.get() {
                Answer::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
                Answer::Failed(why) => {
                    let again = Callback::new(move |()| page.again());
                    view! { <TryAgain title=tr!("anchors.linked.error") why=why again=again /> }.into_any()
                }
                Answer::Ready(page) if page.items.is_empty() => view! { <Empty title=tr!("anchors.linked.empty") /> }.into_any(),
                Answer::Ready(page) => view! {
                    <Rows>{page.items.into_iter().map(row).collect_view()}</Rows>
                    {(page.next_cursor.is_some() && most.get() < 100).then(|| view! {
                        <button type="button" class="vw-bouton po-more" on:click=move |_| most.update(|n| *n += AT_ONCE)>
                            {tr!("anchors.linked.more")}
                        </button>
                    })}
                }.into_any(),
            }}
        </Section>
        <Manage of=of id=id editor=editor refresh=Callback::new(move |()| page.again()) />
    }
}

/// In what way a conversation is about it.
pub fn role(role: &str) -> String {
    match role {
        "focus" => tr!("anchors.role.focus"),
        "mention" => tr!("anchors.role.mention"),
        "origin" => tr!("anchors.role.origin"),
        _ => role.to_string(),
    }
}

pub fn anchor_state(state: &str) -> (Tone, String) {
    match state {
        "live" => (Tone::Success, tr!("anchors.state.live")),
        "moved" => (Tone::Info, tr!("anchors.state.moved")),
        "archived" => (Tone::Muted, tr!("anchors.state.archived")),
        "dangling" => (Tone::Danger, tr!("anchors.state.dangling")),
        _ => (Tone::Warning, tr!("anchors.state.unknown")),
    }
}
