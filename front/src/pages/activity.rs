//! Conversations of this workspace and their main transcript.

use gloo_net::http::Method;
use gloo_timers::callback::Interval;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::conversations::{
    ConversationSeen, HistoryEvent, HistoryPage, Reply, StartConversation, StartedConversation,
    Statement,
};
use po_contract::events::EntityType;
use po_contract::workspaces::ProjectSeen;
use this_app::convergence::Prefix;
use uuid::Uuid;

use super::one::{One, Without, named_here};
use crate::api::{self, Asked, Failure, encoded};
use crate::live;
use crate::nav::{self, Concept};
use crate::reading::{Answer, Known, Reading, Shape, reading};
use crate::shell::{Here, listed};
use crate::tr;
use crate::ui::{
    Each, Empty, Fact, More, Page, Prose, RelativeTime, Row, Rows, RowsToCome, Section, TextArea,
    TryAgain, icon,
};

const SESSIONS: &str = "/api/chat/sessions";
const EVENTS: usize = 100;

impl Known for ConversationSeen {
    fn id(&self) -> Uuid {
        self.session.id
    }
}

fn title(it: &ConversationSeen) -> String {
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
            <details class="po-explained"><summary>{tr!("front.chat.new")}</summary><Compose /></details>
            {body}
        </Page>
    }
}

fn missing() -> Failure {
    Failure::Refused {
        status: 404,
        why: String::new(),
    }
}

fn in_scope(
    it: &ConversationSeen,
    id: Uuid,
    workspace: &str,
    mut projects: impl Iterator<Item = String>,
) -> bool {
    it.id() == id
        && !workspace.is_empty()
        && (it.workspace_slug.as_deref() == Some(workspace)
            || it
                .project_slug
                .as_ref()
                .is_some_and(|project| projects.any(|p| p == *project)))
}

/// The list includes both workspace sessions and sessions of its member
/// projects. A direct session read has no scope parameter, so verify membership
/// before requesting any messages or enabling a reply.
async fn scoped(workspace: String, id: Option<Uuid>) -> Asked<ConversationSeen> {
    let id = id.ok_or_else(missing)?;
    if workspace.is_empty() {
        return Err(missing());
    }
    let it: ConversationSeen = api::get(&format!("{SESSIONS}/{id}")).await?;
    let projects = if it.workspace_slug.as_deref() != Some(&workspace) && it.project_slug.is_some()
    {
        // Always read the membership of this exact slug. The sidebar can
        // still be showing the preceding workspace while a read is pending.
        let at = format!("/api/workspaces/{}/projects", encoded(&workspace));
        api::get::<Vec<ProjectSeen>>(&at).await?
    } else {
        Vec::new()
    };
    if !in_scope(&it, id, &workspace, projects.into_iter().map(|p| p.slug)) {
        return Err(missing());
    }
    Ok(it)
}

#[component]
pub fn Conversation() -> impl IntoView {
    let (here, id) = (Here::using(), named_here());
    move || view! { <Scoped workspace=here.slug.get() id=id.read().parse().ok() /> }
}

#[component]
fn Scoped(workspace: String, id: Option<Uuid>) -> impl IntoView {
    let live = live::using();
    let session = reading(move || {
        live.follow(EntityType::ChatSession);
        live.follow(EntityType::Workspace);
        live.follow(EntityType::Project);
        scoped(workspace.clone(), id)
    });
    let without = Without {
        not_there: tr!("front.chat.notFound"),
        back: Concept::Activity.name(),
        failed: tr!("ui.errorState.title"),
    };
    let page = move |id, it| view! { <Transcript id=id it=it session=session /> };
    view! { <One of=session among=Concept::Activity title=title without=without page=page /> }
}

#[derive(Clone, PartialEq)]
struct History {
    earlier: bool,
    messages: Vec<HistoryEvent>,
}

fn spoken(event: &HistoryEvent) -> Option<(bool, &str)> {
    match &event.event {
        Statement::UserMessage { content } => Some((true, content)),
        Statement::AssistantText {
            content,
            parent_tool_use_id: None,
        } => Some((false, content)),
        _ => None,
    }
}

async fn events(id: Uuid, offset: usize, limit: usize) -> Asked<HistoryPage> {
    let path = format!("{SESSIONS}/{id}/messages?offset={offset}&limit={limit}");
    api::get(&path).await
}

/// The API counts oldest first. Assemble the last N events, checking ranks
/// and bounds *before* filtering invisible events. Newly appended events
/// belong to the next read. Older history has no fixed page limit.
async fn history<F: Future<Output = Asked<HistoryPage>>>(
    wanted: usize,
    mut read: impl FnMut(usize, usize) -> F,
) -> Asked<History> {
    let first = read(0, EVENTS).await?;
    if first.offset != 0 || first.messages.len() > EVENTS {
        return Err(Failure::Inconsistent);
    }
    let end = first.total_count;
    let start = end.saturating_sub(wanted);
    let mut first = (start == 0).then_some(first);
    let mut prefix = Prefix::new(end - start);
    while !prefix.complete() {
        let offset = start + prefix.offset();
        let page = match first.take() {
            Some(page) => page,
            None => read(offset, (end - offset).min(EVENTS)).await?,
        };
        if page.offset != offset || page.total_count < end || page.messages.len() > EVENTS {
            return Err(Failure::Inconsistent);
        }
        prefix = prefix
            .append(offset - start, page.messages, end - start, None, |e| e.seq)
            .map_err(|_| Failure::Inconsistent)?;
    }
    let (mut messages, _) = prefix.finish().ok_or(Failure::Inconsistent)?;
    if messages.windows(2).any(|pair| pair[0].seq >= pair[1].seq) {
        return Err(Failure::Inconsistent);
    }
    messages.retain(|event| spoken(event).is_some());
    Ok(History {
        earlier: start > 0,
        messages,
    })
}

#[component]
fn Transcript(
    id: Uuid,
    it: Memo<Option<ConversationSeen>>,
    session: Reading<ConversationSeen>,
) -> impl IntoView {
    let (live, here) = (live::using(), Here::using());
    let wanted = RwSignal::new(EVENTS);
    let messages = reading(move || {
        live.follow(EntityType::ChatSession);
        history(wanted.get(), move |offset, limit| events(id, offset, limit))
    });
    let refresh = move || {
        session.again();
        messages.again();
    };
    // Persisted turns do not each get a CRUD frame. While this page is open,
    // also catch turns initiated in another tab, with no background writes.
    let timer = StoredValue::new_local(Some(Interval::new(10_000, move || {
        if !document().hidden() {
            refresh();
        }
    })));
    on_cleanup(move || timer.set_value(None));
    let links = move || {
        let it = it.get()?;
        let slug = here.slug.get();
        let related = [
            (Concept::Plans, it.linked_plans),
            (Concept::Tasks, it.linked_tasks),
            (Concept::Proposals, it.linked_rfcs),
        ];
        Some(
            related
                .into_iter()
                .map(|(kind, all)| {
                    all.into_iter().map(|link| {
                        let to = kind.one_at(&slug, &link.id.to_string());
                        view! { <a class="vw-bouton" href=to>{icon(kind.icon())}{link.title}</a> }
                    }).collect_view()
                })
                .collect_view(),
        )
    };
    let message = |event: HistoryEvent| {
        let (user, text) = spoken(&event)?;
        let who = if user {
            tr!("front.chat.user")
        } else {
            tr!("front.chat.assistant")
        };
        let ms = (event.created_at * 1000.0).round() as i64;
        let text = text.to_string();
        Some(view! {
            <article data-chat-seq=event.seq.to_string()>
                <h2>{who} " " <RelativeTime ms=ms /></h2>
                <Prose text=text />
            </article>
        })
    };
    let transcript = move || {
        match messages.get() {
        Answer::Waiting => view! { <RowsToCome /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| messages.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Answer::Ready(page) => view! {
            {page.earlier.then(|| view! {
                <button class="vw-bouton po-more" type="button" on:click=move |_| wanted.update(|n| *n=n.saturating_add(EVENTS))>
                    {tr!("front.chat.earlier")}
                </button>
            })}
            {page.messages.is_empty().then(|| view! { <Empty title=tr!("front.chat.empty") /> })}
            {page.messages.into_iter().filter_map(message).collect_view()}
        }.into_any(),
    }
    };
    let can_reply = move || it.read().as_ref().is_some_and(|it| it.mirror_of.is_none());
    view! {
        <article class="po-page">
            <header class="po-page-head">
                <div>
                    <h1>{move || it.read().as_ref().map(title)}</h1>
                    <p>{move || it.read().as_ref().map(|it| it.model.clone())}</p>
                </div>
                <button class="vw-bouton" type="button" on:click=move |_| refresh()>{tr!("front.chat.refresh")}</button>
            </header>
            <div>{links}</div>
            <Section title=Concept::Activity.name()>{transcript}</Section>
            <Show when=can_reply>
                <Compose reply_to=id on_done=Callback::new(move |()| refresh()) />
            </Show>
        </article>
    }
}

#[component]
fn Compose(
    #[prop(optional)] reply_to: Option<Uuid>,
    #[prop(optional)] on_done: Option<Callback<()>>,
) -> impl IntoView {
    let (draft, busy, error) = (
        RwSignal::new(String::new()),
        RwSignal::new(false),
        RwSignal::new(None),
    );
    let here = Here::using();
    let go = StoredValue::new_local(use_navigate());
    let submit = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        let text = draft.get_untracked();
        if busy.get_untracked() || text.trim().is_empty() {
            return;
        }
        let slug = here.slug.get_untracked();
        busy.set(true);
        error.set(None);
        leptos::task::spawn_local(async move {
            let sent = match reply_to {
                Some(id) => {
                    let path = format!("{SESSIONS}/{id}/messages");
                    let body = Reply { content: &text };
                    api::change(Method::POST, &path, Some(&body))
                        .await
                        .map(|_| None)
                }
                None => {
                    let body = StartConversation {
                        workspace_slug: &slug,
                        message: &text,
                    };
                    api::write::<StartedConversation>(Method::POST, SESSIONS, &body)
                        .await
                        .map(|session| Some(session.session_id))
                }
            };
            if busy.try_set(false).is_some() {
                return;
            }
            match sent {
                Err(why) => error.set(Some(why.said())),
                Ok(new) => {
                    draft.set(String::new());
                    if let Some(done) = on_done {
                        done.try_run(());
                    }
                    if let Some(id) = new {
                        let to = Concept::Activity.one_at(&slug, &id.to_string());
                        go.try_with_value(|go| go(nav::within(&to), Default::default()));
                    }
                }
            }
        });
    };
    let purpose = if reply_to.is_some() { "reply" } else { "new" };
    view! {
        <form data-chat-compose=purpose on:submit=submit>
            <fieldset disabled=busy>
                <TextArea label=tr!("front.chat.message") value=draft error=error />
                <button class="vw-bouton vw-bouton--primaire" type="submit"
                    disabled=move || busy.get() || draft.read().trim().is_empty()>{tr!("front.chat.send")}</button>
            </fieldset>
        </form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    fn ready<T>(read: impl Future<Output = T>) -> T {
        match pin!(read).poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("a test page was not ready"),
        }
    }

    fn page(offset: usize, limit: usize, total_count: usize) -> HistoryPage {
        let messages = (offset..total_count)
            .take(limit)
            .map(|n| HistoryEvent {
                seq: n as i64,
                created_at: n as f64,
                event: Statement::UserMessage {
                    content: n.to_string(),
                },
            })
            .collect();
        HistoryPage {
            offset,
            total_count,
            messages,
        }
    }

    #[test]
    fn history_reads_the_tail_then_extends_it_past_one_thousand_events() {
        for (wanted, start) in [(100, 1053), (200, 953), (1200, 0)] {
            let history = ready(history(wanted, |offset, limit| {
                std::future::ready(Ok(page(offset, limit, 1153)))
            }))
            .unwrap();
            assert_eq!(history.earlier, start != 0);
            let ranks: Vec<_> = history.messages.iter().map(|e| e.seq).collect();
            assert_eq!(ranks, (start..1153).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_repeated_rank_is_not_presented_as_two_messages() {
        let read = history(200, |offset, limit| {
            let mut answer = page(offset, limit, 170);
            if offset == 100 {
                answer.messages[0].seq = 99;
            }
            std::future::ready(Ok(answer))
        });
        assert!(matches!(ready(read), Err(Failure::Inconsistent)));
    }

    #[test]
    fn transcript_skips_non_message_events_but_counts_them_for_pagination() {
        let page: HistoryPage = serde_json::from_value(json!({
            "offset":0, "total_count":5, "messages":[
                {"type":"user_message","content":"start","seq":1,"created_at":1.25},
                {"type":"tool_use","input":{},"seq":2,"created_at":2},
                {"type":"assistant_text","content":"child","parent_tool_use_id":"1","seq":3,"created_at":3},
                {"type":"future_event","seq":4,"created_at":4},
                {"type":"assistant_text","content":"done","seq":5,"created_at":5}
            ]
        })).unwrap();
        let history = ready(history(EVENTS, |_, _| std::future::ready(Ok(page.clone())))).unwrap();
        let visible: Vec<_> = history.messages.iter().filter_map(spoken).collect();
        assert_eq!(visible, [(true, "start"), (false, "done")]);
    }

    #[test]
    fn direct_links_require_the_requested_session_in_this_workspace_or_a_member_project() {
        let id = Uuid::from_u128(10);
        let mut it: ConversationSeen = serde_json::from_value(json!({
            "id":id, "model":"local", "updated_at":"2026-01-01T12:00:00Z",
            "workspace_slug":"here"
        }))
        .unwrap();
        let projects = || ["inside".to_string()].into_iter();
        assert!(in_scope(&it, id, "here", projects()));
        assert!(!in_scope(&it, Uuid::nil(), "here", projects()));
        assert!(!in_scope(&it, id, "elsewhere", projects()));
        it.workspace_slug = None;
        it.project_slug = Some("inside".to_string());
        assert!(in_scope(&it, id, "here", projects()));
        assert!(!in_scope(&it, id, "here", std::iter::empty()));
    }

    #[test]
    fn a_new_conversation_and_a_reply_use_their_own_request_bodies() {
        let new = StartConversation {
            workspace_slug: "atelier",
            message: "start",
        };
        let reply = Reply { content: "again" };
        assert_eq!(
            serde_json::to_value(new).unwrap(),
            json!({"workspace_slug":"atelier", "message":"start"})
        );
        assert_eq!(
            serde_json::to_value(reply).unwrap(),
            json!({"content":"again"})
        );
    }
}
