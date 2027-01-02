//! What happens now in a workspace: who waits for an answer, what stopped, what works, and all that is done, line by line.
//! And the address of a conversation, that is read in the chat, over every page.

pub mod bands;
mod journal;
pub mod now;
pub mod runs;
pub mod waits;

use leptos::prelude::*;
use po_contract::activity::ActivitySnapshot;
use po_contract::conversations::ConversationSeen;
use po_contract::workspaces::ProjectSeen;
use uuid::Uuid;

use self::journal::{IsLive, Journal, Names};
use self::now::{Now, goes_to};
use super::one::named_here;
use crate::api::{self, Asked, Failure, encoded};
use crate::chat::{Chat, List, View, asked};
use crate::live::Line;
use crate::nav::Concept;
use crate::shell::Here;
use crate::ui::{Page, Section, TryAgain};
use crate::{tr, trn};

/// What asks for somebody first, then what stopped, then what goes on by itself.
#[component]
pub fn Activity() -> impl IntoView {
    let here = Here::using();
    let now = Now::read(false);
    let line = RwSignal::new(Line::Opening);
    // What an event of the journal does not name: what works says it, and what has ended since keeps its name.
    let known = RwSignal::new(Names::new());
    Effect::new(move |_| {
        if let Some(now) = now.snapshot() {
            known.update(|names| names.extend(names_in(now)));
        }
    });
    let names = Signal::derive(move || {
        let projects = here.projects.ready().unwrap_or_default();
        let projects = projects.into_iter().map(|it| (it.id.to_string(), it.name));
        projects.chain(known.get()).collect::<Names>()
    });

    // What the page has, in one line; each word leads to its part.
    let sums = move || {
        let part = |to: &'static str, class: &'static str, n: usize, says: String| {
            (n > 0).then(|| view! { <button type="button" class=format!("po-now-sum {class}") on:click=move |_| goes_to(to)>{says}</button> })
        };
        let (asks, stops) = (now.asked.read().len(), now.stopped.read().len());
        let (goes, reads) = (now.works.get(), now.to_read.read().len());
        view! {
            {part("asked", "po-now-sum--asked", asks, trn!("front.now.sum.asked.one", "front.now.sum.asked.other", asks))}
            {part("stopped", "", stops, trn!("front.now.sum.stopped.one", "front.now.sum.stopped.other", stops))}
            {part("running", "", goes, trn!("front.now.sum.running.one", "front.now.sum.running.other", goes))}
            {part("to-read", "", reads, trn!("front.now.sum.read.one", "front.now.sum.read.other", reads))}
        }
    };
    let workspace = move || here.slug.get();
    view! {
        <Page title=Concept::Activity.name() says=tr!("nomenclature.activity.description")
            action=ViewFnOnce::from(move || view! { <IsLive line=line /> })
            under=ViewFnOnce::from(move || view! { <p class="po-now-sums">{sums}</p> })>
            {now.asks()}
            {now.goes()}
            {now.reads(usize::MAX)}
            <Section title=tr!("activity.hub.log")>
                {move || view! { <Journal workspace=workspace() line=line names=names /> }}
            </Section>
        </Page>
    }
}

/// What all that works is called, by what its events are known by.
fn names_in(now: ActivitySnapshot) -> Names {
    let plans = now.plan_runs.into_iter();
    let plans = plans.map(|it| (it.run_id, it.plan_title));
    let protocols = now.protocol_runs.into_iter();
    let protocols = protocols.map(|it| (it.run_id, it.protocol_name));
    let is_said = |it: &String| !it.trim().is_empty();
    let talks = now.chat_sessions.into_iter();
    let talks = talks.map(|it| (it.session_id, it.title.filter(is_said).or(it.preview)));
    let all = plans.chain(protocols).chain(talks);
    all.filter_map(|(id, name)| Some((id.to_string(), name?)))
        .collect()
}

fn missing() -> Failure {
    Failure::Refused {
        status: 404,
        why: String::new(),
        code: None,
        fault: None,
    }
}

fn in_scope(
    it: &ConversationSeen,
    id: Uuid,
    workspace: &str,
    mut projects: impl Iterator<Item = String>,
) -> bool {
    it.session.id == id
        && !workspace.is_empty()
        && (it.workspace_slug.as_deref() == Some(workspace)
            || it
                .project_slug
                .as_ref()
                .is_some_and(|project| projects.any(|p| p == *project)))
}

/// An address of this workspace leads to what is in it: the conversation of another one, or of nobody, is not there. It is
/// known before anything that was said in it is asked for.
async fn scoped(workspace: String, id: Option<Uuid>) -> Asked<ConversationSeen> {
    let id = id.ok_or_else(missing)?;
    if workspace.is_empty() {
        return Err(missing());
    }
    let it: ConversationSeen = api::get(&format!("/api/chat/sessions/{id}")).await?;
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

/// The address of one: it opens it over the page, for whoever comes from elsewhere. Once one is there, the address says what
/// the chat shows, and it is that one that comes back.
#[component]
pub fn Conversation() -> impl IntoView {
    let (chat, here, id) = (Chat::using(), Here::using(), named_here());
    let wrong = RwSignal::new(None::<Failure>);
    let tries = Trigger::new();
    Effect::new(move |_| {
        tries.track();
        let (workspace, id) = (here.slug.get(), id.read().parse().ok());
        let search = window().location().search().unwrap_or_default();
        if asked(&search).0.is_some() {
            return;
        }
        wrong.set(None);
        leptos::task::spawn_local(async move {
            match scoped(workspace, id).await {
                // One that went elsewhere meanwhile stays there.
                Ok(it) if named_is(it.session.id) => {
                    chat.id.set(Some(it.session.id));
                    chat.view.set(View::Whole);
                }
                Ok(_) => {}
                Err(why) => {
                    wrong.try_set(Some(why));
                }
            }
        });
    });
    move || match wrong.get() {
        None => view! { <Activity /> }.into_any(),
        Some(why) if why.is_not_there() => {
            view! { <Page title=tr!("front.chat.notFound")><List /></Page> }.into_any()
        }
        Some(why) => {
            let again = Callback::new(move |()| tries.notify());
            let title = tr!("ui.errorState.title");
            view! { <Page title=Concept::Activity.name()><TryAgain title=title why=why again=again /></Page> }.into_any()
        }
    }
}

/// The page is still that of this one.
fn named_is(id: Uuid) -> bool {
    let path = window().location().pathname().unwrap_or_default();
    path.contains(&id.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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
}
