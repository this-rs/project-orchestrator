//! The conversations of this workspace.

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::ConversationSeen;
use po_contract::events::EntityType;
use uuid::Uuid;

use super::conversation::New;
use crate::nav::Concept;
use crate::reading::{Answer, Known, Shape};
use crate::shell::{Here, listed};
use crate::tr;
use crate::ui::{
    Each, Empty, Fact, More, Page, RelativeTime, Row, Rows, RowsToCome, TryAgain, icon,
};

pub(super) const SESSIONS: &str = "/api/chat/sessions";

impl Known for ConversationSeen {
    fn id(&self) -> Uuid {
        self.session.id
    }
}

pub(super) fn title(it: &ConversationSeen) -> String {
    it.session
        .title
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| tr!("anchors.linked.untitled"))
}

fn streaming(it: &ConversationSeen) -> bool {
    it.session.activity.as_ref().is_some_and(|a| a.streaming)
}

#[component]
pub fn Activity() -> impl IntoView {
    // Drop the previous workspace's pages and draft when the slug changes.
    let here = Here::using();
    move || view! { <Sessions workspace=here.slug.get() /> }
}

#[component]
fn Sessions(workspace: String) -> impl IntoView {
    let list = listed::<ConversationSeen>(SESSIONS, 50, EntityType::ChatSession, Vec::new);
    let shape = Memo::new(move |_| list.state.with(|s| Shape::of(s, |p| p.items.is_empty())));
    let items = Signal::derive(move || match list.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    });
    let row = move |it: ConversationSeen| {
        let href = Concept::Activity.one_at(&workspace, &it.id().to_string());
        let id = it.id().to_string();
        let ms = it.session.updated_at.timestamp_millis();
        let active = streaming(&it);
        let session_id = it.id();
        let own =
            it.mirror_of.is_none() && it.workspace_slug.as_deref() == Some(workspace.as_str());
        let slug = workspace.clone();
        view! {
            <Row title=title(&it) href=href says=it.preview.unwrap_or_default()
                leading=ViewFnOnce::from(move || view! {
                    <span data-chat-session=id>{icon(lu::LuMessageSquare)}</span>
                })
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
                menu=ViewFnOnce::from(move || (own && !active).then(|| view! {
                    <super::session_actions::Actions id=session_id workspace=slug done=Callback::new(move |()| list.again()) />
                }))
                facts=ViewFnOnce::from(move || view! {
                    {active.then(|| view! { <Fact says=tr!("anchors.linked.active") /> })}
                    {it.project_slug.map(|slug| view! { <Fact says=slug /> })}
                    <Fact says=it.model />
                }) />
        }
    };
    let body = move || match shape.get() {
        Shape::Waiting => view! { <RowsToCome /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| list.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing => view! { <Empty title=tr!("front.chat.none") /> }.into_any(),
        Shape::Something => {
            let row = row.clone();
            view! {
                <Rows><Each of=items row=row /></Rows>
                <Show when=move || items.read().len() < list.total().unwrap_or_default()>
                    <More list=list />
                </Show>
            }
            .into_any()
        }
    };
    view! {
        <Page title=Concept::Activity.name() count=Signal::derive(move || list.total())>
            <details class="po-explained"><summary>{tr!("front.chat.new")}</summary><New /></details>
            {body}
        </Page>
    }
}
