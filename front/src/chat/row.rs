//! One conversation in the list: what it is called, what it does, where it works, and what it is about.

use gloo_net::http::Method;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{ActivitySeen, ConversationSeen, SpawnedBySeen, Subject};
use po_contract::settings::ProvidersSeen;
use uuid::Uuid;

use super::doing::{Now, doing};
use super::rename::Renames;
use super::{Chat, at, bare, title};
use crate::api;
use crate::nav::{Concept, in_workspace};
use crate::pages::SessionActions;
use crate::reading::{Answer, Paged, Reading, reading};
use crate::shell::Here;
use crate::ui::{Action, RelativeTime, RowMenu, icon, use_notices};
use crate::{tr, trn};

/// What the conversations run on, by the names that somebody gave them.
#[derive(Clone, Copy)]
pub struct Providers(pub Reading<ProvidersSeen>);

/// What a call may do in it, in a colour, and in words for whoever does not see it.
fn mode(it: &str) -> (&'static str, String) {
    match it {
        "trust" | "bypassPermissions" => ("po-mode--trust", tr!("toolPolicy.session.trust")),
        "auto_edits" | "acceptEdits" => ("po-mode--edits", tr!("toolPolicy.session.auto_edits")),
        "ask" | "default" | "manual" => ("po-mode--ask", tr!("toolPolicy.session.ask")),
        "plan_only" | "plan" => ("po-mode--plan", tr!("toolPolicy.session.plan_only")),
        other => ("po-mode--plan", other.to_string()),
    }
}

fn opened_by(it: &SpawnedBySeen, mirror: bool) -> (&'static str, String) {
    match &*it.kind {
        _ if mirror => ("violet", tr!("chatA-messages.spawn.mirrorClaudeCode")),
        "runner" => ("blue", tr!("chatA-messages.spawn.runner")),
        "delegation" => ("amber", tr!("chatA-messages.spawn.delegation")),
        "pipeline" => ("blue", tr!("chatA-messages.spawn.pipeline")),
        "gate" => ("amber", tr!("chatA-messages.spawn.gate")),
        "trigger" => ("teal", tr!("chatA-messages.spawn.trigger")),
        _ => ("violet", tr!("chatA-messages.spawn.conversation")),
    }
}

/// Who opened it, when nobody did it by hand.
pub fn origin(it: &ConversationSeen) -> Option<AnyView> {
    let by = it.spawned_by.as_ref()?;
    let (tone, says) = opened_by(by, it.mirror_of.is_some());
    Some(view! { <span class=format!("po-origin po-origin--{tone}")>{icon(lu::LuGitBranch)}{says}</span> }.into_any())
}

/// What it cost, when it is worth a word.
pub fn cost(it: &ConversationSeen) -> Option<String> {
    let usd = it.total_cost_usd.filter(|it| *it >= 0.005);
    usd.map(|usd| format!("${usd:.2}"))
}

/// `claude-opus-4-5-20251101` is `opus-4-5`.
pub fn short_model(model: &str) -> &str {
    let model = model.strip_prefix("claude-").unwrap_or(model);
    match model.rsplit_once('-') {
        Some((name, day)) if day.len() == 8 && day.bytes().all(|it| it.is_ascii_digit()) => name,
        _ => model,
    }
}

/// `/home/somebody/work` is `~/work`.
pub fn short_path(path: &str) -> String {
    let home = ["/Users/", "/home/"]
        .iter()
        .find_map(|it| path.strip_prefix(it));
    match home.and_then(|rest| rest.split_once('/')) {
        Some((_, rest)) => format!("~/{rest}"),
        None => path.to_string(),
    }
}

// The list seeded Now, then a later activity poll can remove a finished
// turn. Falling back to the original row would keep routing hidden forever.
fn can_route(it: &ConversationSeen, workspace: &str, activity: Option<&ActivitySeen>) -> bool {
    !workspace.is_empty()
        && it.workspace_slug.as_deref() == Some(workspace)
        && it.mirror_of.is_none()
        && !activity.is_some_and(|a| a.streaming)
}

#[component]
pub fn Row(id: Uuid, list: Paged<ConversationSeen>, now: Now) -> impl IntoView {
    let (chat, notices) = (Chat::using(), use_notices());
    let it = Memo::new(move |before: Option<&Option<ConversationSeen>>| {
        list.state.track();
        // What is taken away leaves the list by itself: meanwhile, its row says what it said.
        list.one(id).or_else(|| before.cloned().flatten())
    });
    let named = Memo::new(move |_| it.read().as_ref().map(title).unwrap_or_default());
    let does = Memo::new(move |_| now.read().get(&id).and_then(doing));
    let asks = Memo::new(move |_| now.read().get(&id).is_some_and(|it| it.awaits_an_answer()));
    let is_there = Memo::new(move |_| *chat.id.read() == Some(id));
    let renames = RwSignal::new(false);

    // A link, for whoever wants it in a tab of its own. Pressed, it opens here (`opens_what_is_pressed`).
    let here = Here::using();
    let href = move || in_workspace(true, &here.slug.read(), &format!("chat/{id}"));
    // A project filter can also return another workspace's sessions. Keep the
    // editor mounted through unrelated list updates, but close it on a turn.
    let editable = Memo::new(move |_| {
        let it = it.read();
        let it = it.as_ref()?;
        let slug = here.slug.get();
        can_route(it, &slug, now.read().get(&id)).then_some(slug)
    });
    let keys = move |event: web_sys::KeyboardEvent| {
        if event.key() == "F2" {
            event.prevent_default();
            renames.set(true);
        }
    };
    let delete = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("front.chat.deleted"));
                    if chat.id.get_untracked() == Some(id) {
                        chat.id.set(None);
                    }
                    list.again();
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let actions = vec![
        Action::new(tr!("front.chat.rename"), lu::LuPencil, move || {
            renames.set(true)
        }),
        Action::new(tr!("siteKnowledge.shared.delete"), lu::LuTrash2, delete)
            .once_sure(tr!("front.chat.deleteTitle"), tr!("front.chat.deleteSays")),
    ];
    let head = move || match renames.get() {
        true => {
            let before = named.get_untracked();
            let done = move |title| list.amend(id, |it| it.session.title = Some(title));
            view! { <Renames id=id before=before open=renames on_done=done /> }.into_any()
        }
        false => view! {
            <a class="po-chats-name" href=href aria-current=move || is_there.get().then_some("true")
                on:keydown=keys on:dblclick=move |_| renames.set(true)>
                <bdi>{named}</bdi>
            </a>
        }
        .into_any(),
    };
    let when = Memo::new(move |_| {
        let it = it.read();
        it.as_ref()
            .map(|it| it.session.updated_at.timestamp_millis())
    });
    let preview = move || {
        let preview = it.read().as_ref()?.preview.clone()?;
        let preview = bare(preview.trim());
        (!preview.is_empty() && preview != named.get().trim()).then_some(preview)
    };
    let second = move || match does.get() {
        Some(does) => Some(
            view! {
                <p class=format!("po-doing {}", does.tone.class()) title=does.whole>
                    <span>{does.says}</span>
                </p>
            }
            .into_any(),
        ),
        None => preview()
            .map(|says| view! { <p class="po-chats-says" dir="auto">{says}</p> }.into_any()),
    };
    view! {
        <li class="po-chats-one" class:po-chats-one--there=is_there data-chat-session=id.to_string()>
            <div>
                <p class="po-chats-head">
                    <Show when=move || does.read().as_ref().is_some_and(|it| it.moves)>
                        <i class="po-pulse" class:po-pulse--blocked=move || asks.get()></i>
                    </Show>
                    {head}
                    <Show when=move || asks.get()>
                        <span class="po-chats-asks" role="status">{icon(lu::LuMessageCircle)}{tr!("session.timeline.status.blocked")}</span>
                    </Show>
                    {move || when.get().map(|ms| view! { <RelativeTime ms=ms /> })}
                </p>
                {second}
                {move || it.get().map(|it| view! { <Facts it=it /> })}
                {move || editable.get().map(|workspace| view! {
                    <SessionActions id=id workspace=workspace done=Callback::new(move |()| list.again()) />
                })}
                <Children id=id many=Memo::new(move |_| it.read().as_ref().map_or(0, |it| it.children)) now=now />
            </div>
            <RowMenu of=named actions=actions />
        </li>
    }
}

/// Where it works, how much was said in it, and on what.
#[component]
fn Facts(it: ConversationSeen) -> impl IntoView {
    let place = match (&it.workspace_slug, &it.project_slug) {
        (Some(slug), _) => Some(("po-place po-place--workspace", lu::LuHexagon, slug.clone())),
        (None, Some(slug)) => Some(("po-place", lu::LuBox, slug.clone())),
        _ => None,
    };
    let mode = it.permission_mode.as_deref().map(mode).map(
        |(class, says)| view! { <i class=format!("po-mode {class}") role="img" aria-label=says.clone() title=says></i> },
    );
    // It tells something where there are several. One that is no longer there is called by its id.
    let providers = use_context::<Providers>();
    let runs_on = it.provider_id.clone();
    let provider = Memo::new(move |_| {
        let id = runs_on.as_deref()?;
        let all = providers?.0.ready()?.providers;
        let known = all.iter().find(|it| it.id == id);
        let says = known.map_or_else(|| id.to_string(), |it| it.label.clone());
        (all.len() > 1 || known.is_none_or(|it| it.kind != "claude_code")).then_some(says)
    });
    let model = (!it.model.is_empty()).then(|| short_model(&it.model).to_string());
    let costs = cost(&it);
    let origin = origin(&it);
    // One without a project works in a folder that the server made: its name says nothing to anybody.
    let is_nowhere = it.execution_place.as_deref() == Some("neutral");
    let folder = (!it.cwd.is_empty() && !is_nowhere).then(|| (it.cwd.clone(), short_path(&it.cwd)));
    let subjects = [
        (Concept::Plans, it.linked_plans),
        (Concept::Proposals, it.linked_rfcs),
        (Concept::Tasks, it.linked_tasks),
    ];
    view! {
        <p class="po-chats-facts">
            {place.map(|(class, drawing, slug)| view! { <span class=class>{icon(drawing)}<bdi>{slug}</bdi></span> })}
            <span>{trn!("chatA-page.messagesOne", "chatA-page.messagesMany", it.message_count)}</span>
            {move || provider.get().map(|it| view! { <span class="po-provider">{it}</span> })}
            {(mode.is_some() || model.is_some()).then(|| view! { <span title=it.model>{mode}<bdi>{model}</bdi></span> })}
            {costs.map(|it| view! { <span>{it}</span> })}
            {origin}
        </p>
        <Subjects folder=folder all=subjects />
    }
}

/// Past this many, they are counted: one unfolds them.
const FEW: usize = 3;

#[component]
fn Subjects(folder: Option<(String, String)>, all: [(Concept, Vec<Subject>); 3]) -> impl IntoView {
    let here = Here::using();
    let many: usize = all.iter().map(|it| it.1.len()).sum();
    if many == 0 && folder.is_none() {
        return None;
    }
    let unfolded = RwSignal::new(false);
    let counts = all
        .iter()
        .filter(|it| !it.1.is_empty())
        .map(|(kind, all)| (kind.icon(), kind.name(), all.len()))
        .collect::<Vec<_>>();
    let link = move |kind: Concept, it: Subject| {
        let slug = here.slug.get_untracked();
        let to = kind.one_at(&slug, &it.id.to_string());
        view! { <a class="po-subject" href=to title=format!("{} · {}", kind.name(), it.title)>{icon(kind.icon())}<bdi>{it.title.clone()}</bdi></a> }
    };
    let links = all
        .into_iter()
        .flat_map(|(kind, all)| all.into_iter().map(move |it| (kind, it)))
        .map(|(kind, it)| link(kind, it))
        .collect_view();
    let count = |(drawing, name, many): (Icon, String, usize)| view! { <span title=name>{icon(drawing)}{many}</span> };
    let folded = many > FEW;
    Some(view! {
        <div class="po-chats-about">
            <p>
                {folder.map(|(whole, short)| view! { <span class="po-folder" title=whole>{icon(lu::LuFolder)}<bdi>{short}</bdi></span> })}
                {folded.then(|| view! {
                    {counts.into_iter().map(count).collect_view()}
                    <button type="button" class="po-link" aria-expanded=move || unfolded.get().to_string()
                        on:click=move |_| unfolded.update(|it| *it = !*it)>
                        {move || if unfolded.get() { tr!("ui.showLess") } else { tr!("ui.showMore") }}
                    </button>
                })}
            </p>
            <p class="po-chats-links" class:po-chats-links--all=folded hidden=move || folded && !unfolded.get()>{links}</p>
        </div>
    })
}

/// Those that were opened from this one. They are read when one asks for them.
#[component]
fn Children(id: Uuid, many: Memo<usize>, now: Now) -> impl IntoView {
    let unfolded = RwSignal::new(false);
    let all = move || {
        let chat = Chat::using();
        let read = reading(move || {
            // One more, or one less.
            many.track();
            let at = format!("{}/children", at(id));
            async move { api::get::<Vec<ConversationSeen>>(&at).await }
        });
        let one = move |it: ConversationSeen| {
            let (id, ms) = (it.session.id, it.session.updated_at.timestamp_millis());
            let known = it.session.activity.clone();
            let works = move || {
                let now = now.read();
                now.get(&id)
                    .or(known.as_ref())
                    .is_some_and(|it| it.streaming)
            };
            view! {
                <li>
                    <button type="button" on:click=move |_| chat.opens(id)>
                        <i class="po-dot" class:po-dot--works=works></i><bdi>{title(&it)}</bdi><RelativeTime ms=ms />
                    </button>
                </li>
            }
        };
        move || match read.get() {
            Answer::Waiting => view! { <p class="po-hint">{tr!("ui.loading")}</p> }.into_any(),
            Answer::Failed(why) => {
                view! { <p class="po-hint" role="alert">{why.said()}</p> }.into_any()
            }
            Answer::Ready(all) => {
                view! { <ul>{all.into_iter().map(one).collect_view()}</ul> }.into_any()
            }
        }
    };
    view! {
        <Show when=move || { many.get() > 0 }>
            <div class="po-chats-children">
                <button type="button" aria-expanded=move || unfolded.get().to_string() on:click=move |_| unfolded.update(|it| *it = !*it)>
                    {icon(lu::LuChevronRight)}{icon(lu::LuGitBranch)}
                    {move || trn!("front.chat.list.children.one", "front.chat.list.children.other", many.get())}
                </button>
                <Show when=move || unfolded.get()>{all()}</Show>
            </div>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routing_follows_live_activity_after_a_missed_turn_end() {
        let mut it: ConversationSeen = serde_json::from_value(serde_json::json!({
            "id": "00000000-0000-0000-0000-000000000001", "workspace_slug": "here",
            "model": "local", "updated_at": "2026-01-01T12:00:00Z",
            "activity": {"streaming": true}
        }))
        .unwrap();
        assert!(!can_route(&it, "here", it.session.activity.as_ref()));
        assert!(can_route(&it, "here", None));
        assert!(can_route(&it, "here", Some(&ActivitySeen::default())));
        assert!(!can_route(&it, "elsewhere", None));
        it.mirror_of = Some("original".into());
        assert!(!can_route(&it, "here", None));
    }

    #[test]
    fn a_model_and_a_folder_are_said_short() {
        assert_eq!(short_model("claude-opus-4-5-20251101"), "opus-4-5");
        assert_eq!(short_model("gpt-5.2-codex"), "gpt-5.2-codex");
        assert_eq!(short_model("lent"), "lent");
        assert_eq!(short_path("/Users/theo/projects/this"), "~/projects/this");
        assert_eq!(short_path("/home/theo"), "/home/theo");
        assert_eq!(short_path("/srv/data"), "/srv/data");
    }
}
