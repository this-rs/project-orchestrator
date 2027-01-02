//! What asks for somebody: an assistant that is stopped until one answers, a work that stopped and that one can take up
//! again, and what is only to be read.

use gloo_net::http::Method;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::attention::{
    OrphanRequest, QuestionOption, RequestKind, RunnerState, StuckReason, TaskRef, ThinkingItem,
    ThinkingKind, Thread, WaitingRequest,
};
use po_contract::conversations::{Permit, Reply};
use po_contract::decisions::DecisionStatus;
use serde_json::json;
use uuid::Uuid;

use super::bands::{Asked, From, Stopped};
use super::runs::Marks;
use crate::api::{self, Asked as Said, Failure, encoded};
use crate::chat::tool_named;
use crate::nav::Concept;
use crate::pages::decisions::change_status;
use crate::pages::notes::confirm;
use crate::shell::Here;
use crate::ui::{
    Action, Each, Fact, RelativeTime, Row, RowMenu, Rows, Tone, icon, use_notices, words,
};
use crate::{tr, trn};

fn at(session: Uuid) -> String {
    format!("/api/chat/sessions/{session}")
}

/// The conversation, that opens over the page.
#[component]
fn Conversation(id: Uuid, #[prop(into)] name: String) -> impl IntoView {
    let href = Here::using().leads_to("chat_session", &id.to_string());
    view! { <a class="po-link" href=move || href.get()>{icon(lu::LuMessageCircle)}<bdi>{name}</bdi></a> }
}

/// The conversation that asks, and the plan that it works on.
#[component]
fn Origin(session: Uuid, from: From) -> impl IntoView {
    let here = Here::using();
    let name = from
        .conversation
        .unwrap_or_else(|| tr!("front.now.untitled"));
    let plan = from.plan.map(|(id, title)| {
        let href = here.one(Concept::Plans, id);
        view! { <a class="po-link" href=href>{icon(lu::LuClipboardList)}<bdi>{title}</bdi></a> }
    });
    view! { <p class="po-wait-from"><Conversation id=session name=name />{plan}</p> }
}

/// Sends a message to a conversation: one that ended starts again with it.
async fn writes(session: Uuid, content: &str) -> Said<()> {
    let with = Reply {
        content,
        ..Reply::default()
    };
    api::change(
        Method::POST,
        &format!("{}/messages", at(session)),
        Some(&with),
    )
    .await
}

/// The answers that a question offers, and one's own words.
#[component]
fn Answers(
    id: String,
    session: Uuid,
    options: Vec<QuestionOption>,
    /// What is sent, from what was chosen or typed.
    says: Callback<String, String>,
    then: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let (typed, busy) = (RwSignal::new(String::new()), RwSignal::new(false));
    let sends = move |answer: String| {
        let answer = answer.trim().to_string();
        if answer.is_empty() || busy.get_untracked() {
            return;
        }
        busy.set(true);
        leptos::task::spawn_local(async move {
            match writes(session, &says.run(answer)).await {
                Ok(()) => {
                    notices.done(tr!("front.now.sent"));
                    typed.try_set(String::new());
                    then.run(());
                }
                Err(why) => notices.failed(why.said()),
            }
            busy.try_set(false);
        });
    };
    let options = options.into_iter().map(|QuestionOption { label, description }| {
        let answer = label.clone();
        view! {
            <button type="button" class="vw-bouton po-wait-option" disabled=busy on:click=move |_| sends(answer.clone())>
                <b dir="auto">{label}</b>{description.map(|it| view! { <span dir="auto">{it}</span> })}
            </button>
        }
    });
    let options = options.collect_view();
    let field = format!("answer-{id}");
    view! {
        {(!options.is_empty()).then(|| view! { <div class="po-wait-options" role="group" aria-label=tr!("front.now.answers")>{options}</div> })}
        <form class="po-wait-own" on:submit=move |event| { event.prevent_default(); sends(typed.get_untracked()); }>
            <input type="text" class="vw-champ-saisie" id=field.clone() dir="auto" autocomplete="off" aria-label=tr!("front.now.ownWords") placeholder=tr!("front.now.ownWords")
                prop:value=typed readonly=busy on:input=move |event| typed.set(event_target_value(&event)) />
            <button type="submit" class="vw-bouton" disabled=move || busy.get() || typed.read().trim().is_empty()>{tr!("front.now.send")}</button>
        </form>
    }
}

/// An assistant that is stopped until one answers. What it asks is there whole: that is what one decides on.
#[component]
pub fn Request(it: Asked, again: Callback<()>) -> impl IntoView {
    let WaitingRequest {
        request_id,
        kind,
        session_id,
        tool_name,
        text,
        options,
        requested_at,
        ..
    } = it.request;
    let notices = use_notices();
    // Said on the card, and it stays: nothing more can be decided here.
    let (busy, over) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let (drawing, title) = match kind {
        RequestKind::Permission => (
            lu::LuShieldQuestion,
            match &tool_name {
                Some(tool) => tr!("front.now.wants", tool = tool_named(tool)),
                None => tr!("front.chat.permission"),
            },
        ),
        RequestKind::Question => (lu::LuMessageCircleQuestion, tr!("front.now.asks")),
    };
    let request = StoredValue::new(request_id.clone());
    let answers = move |allow: bool| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        let to = format!(
            "{}/permissions/{}",
            at(session_id),
            encoded(&request.read_value())
        );
        leptos::task::spawn_local(async move {
            let with = Permit {
                allow,
                scope: "once",
            };
            match api::change(Method::POST, &to, Some(&with)).await {
                Ok(()) => notices.done(match allow {
                    true => tr!("chatA-tools.permission.allowed"),
                    false => tr!("chatA-tools.permission.denied"),
                }),
                Err(Failure::Refused { status: 409, .. }) => {
                    over.try_set(Some(tr!("front.now.decided")));
                }
                Err(Failure::Refused { status: 410, .. }) => {
                    over.try_set(Some(tr!("front.now.ended")));
                }
                Err(why) => {
                    notices.failed(why.said());
                    busy.try_set(false);
                }
            }
            again.run(());
        });
    };
    let what = match kind {
        RequestKind::Permission => {
            view! { <pre class="po-wait-what" dir="ltr" tabindex="0">{text}</pre> }.into_any()
        }
        RequestKind::Question => {
            view! { <p class="po-wait-question" dir="auto">{text}</p> }.into_any()
        }
    };
    let answer = match kind {
        RequestKind::Permission => view! {
            <div class="po-wait-does" role="group" aria-label=tr!("chatA-tools.permission.actions")>
                <button type="button" class="vw-bouton vw-bouton--primaire" disabled=busy on:click=move |_| answers(true)>
                    {tr!("chatA-tools.permission.allowOnce")}
                </button>
                <button type="button" class="vw-bouton" disabled=busy on:click=move |_| answers(false)>
                    {tr!("chatA-tools.permission.deny")}
                </button>
            </div>
        }
        .into_any(),
        RequestKind::Question => view! {
            <Answers id=request_id session=session_id options=options says=Callback::new(|it| it) then=again />
        }
        .into_any(),
    };
    view! {
        <li class="po-wait">
            <p class="po-wait-head">{icon(drawing)}<b>{title}</b><RelativeTime ms=requested_at.timestamp_millis() /></p>
            {what}
            <Origin session=session_id from=it.from />
            {move || over.get().map(|why| view! { <p class="po-hint" role="status">{why}</p> })}
            <div hidden=move || over.read().is_some()>{answer}</div>
        </li>
    }
}

fn why(reason: StuckReason) -> (Tone, String) {
    match reason {
        StuckReason::Failed => (Tone::Danger, tr!("front.now.stuck.failed")),
        StuckReason::BudgetExceeded => (Tone::Warning, tr!("front.now.stuck.budget")),
        StuckReason::TaskBlocked => (Tone::Warning, tr!("front.now.stuck.blocked")),
        StuckReason::SessionError => (Tone::Danger, tr!("front.now.stuck.session")),
        StuckReason::OrphanRequest => (Tone::Warning, tr!("front.now.stuck.request")),
    }
}

/// The plan that runs already: only one does at a time.
pub fn is_taken(runner: &RunnerState, plan: Uuid) -> Option<(Uuid, String)> {
    let busy = runner.busy_with.as_ref()?;
    (busy.plan_id != plan).then(|| (busy.plan_id, busy.plan_title.clone()))
}

/// A plan that stopped: why, what is left to do, and what one has to unblock first.
#[component]
fn Plan(it: Thread, runner: Signal<RunnerState>, again: Callback<()>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let busy = RwSignal::new(false);
    let plan = it.plan.as_ref().map(|plan| plan.id);
    let (tone, reason) = it.stuck_reason.map_or((Tone::Neutral, String::new()), why);
    let title = it.title.clone();
    let href = plan.map(|id| here.one(Concept::Plans, id));
    let taken = Memo::new(move |_| is_taken(&runner.read(), plan?));
    let session = it.sessions.first().map(|it| it.id);
    let named = StoredValue::new(title.clone());
    let resumes = move |_| {
        let Some(plan) = plan.filter(|_| !busy.get_untracked()) else {
            return;
        };
        busy.set(true);
        leptos::task::spawn_local(async move {
            let with = json!({"cwd": ".", "triggered_by": "manual"});
            match api::change(Method::POST, &format!("/api/plans/{plan}/run"), Some(&with)).await {
                Ok(()) => notices.done(tr!("front.now.resumed", title = named.get_value())),
                Err(why) => notices.failed(why.said()),
            }
            busy.try_set(false);
            again.run(());
        });
    };
    let left = it.resume.as_ref().map(|it| {
        let (rerun, done) = (it.rerun_count as usize, it.done_count as usize);
        let rerun = trn!("front.now.rerun.one", "front.now.rerun.other", rerun);
        let done = (done > 0).then(|| trn!("front.now.done.one", "front.now.done.other", done));
        view! { <Fact drawing=lu::LuListTodo says=rerun />{done.map(|says| view! { <Fact says=says /> })} }
    });
    let blocked = (!it.blocked_tasks.is_empty()).then(|| {
        let task = |TaskRef { id, title }: TaskRef| {
            view! { <li><a class="po-link" href=here.one(Concept::Tasks, id)><bdi>{title}</bdi></a></li> }
        };
        let tasks = it.blocked_tasks.clone().into_iter().map(task).collect_view();
        view! { <div class="po-now-blocked"><p>{tr!("front.now.skips")}</p><ul>{tasks}</ul></div> }
    });
    let can = it.resume.is_some() && plan.is_some();
    let does = move || {
        let taken = taken.get();
        let is_taken = taken.is_some();
        let by = taken.map(|(id, title)| {
            view! { <span class="po-hint">{tr!("front.now.taken")}" "<a class="po-link" href=here.one(Concept::Plans, id)><bdi>{title}</bdi></a></span> }
        });
        view! {
            {can.then(|| view! {
                <button type="button" class="vw-bouton" disabled=move || is_taken || busy.get() on:click=resumes>{icon(lu::LuPlay)}{tr!("front.now.resume")}</button>
            })}
            {session.map(|id| view! { <Conversation id=id name=tr!("front.now.open") /> })}
            {by}
        }
    };
    let facts = view! {
        <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{reason}</span>
        {left}
        <Marks waves=it.waves.clone() />
        {blocked}
        <div class="po-now-does">{does}</div>
    };
    let since = it.since.timestamp_millis();
    let href = MaybeProp::derive(move || href.map(|it| it.get()));
    view! {
        <Row title=title href=href tone=Signal::stored(tone) trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=since /> })
            facts=ViewFnOnce::from(move || facts) />
    }
}

/// A request whose conversation ended before the answer. Nothing was done; a message starts it again.
#[component]
fn Lost(it: OrphanRequest, from: From, again: Callback<()>) -> impl IntoView {
    let asked = it.text.clone();
    let named = from.conversation.clone();
    let title = named.unwrap_or_else(|| tr!("front.now.untitled"));
    let (tone, reason) = why(StuckReason::OrphanRequest);
    let plan = From {
        conversation: Some(tr!("front.now.takesUp")),
        plan: from.plan,
    };
    let session = it.session_id;
    let answer = match it.kind {
        RequestKind::Permission => {
            view! { <p class="po-hint">{tr!("front.now.nothingRan")}</p> }.into_any()
        }
        RequestKind::Question => {
            let says = Callback::new(move |answer: String| {
                tr!("front.now.myAnswer", question = asked, answer = answer)
            });
            view! { <Answers id=it.request_id session=session options=it.options says=says then=again /> }.into_any()
        }
    };
    let text = it.text;
    let facts = view! {
        <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{reason}</span>
        {it.tool_name.map(|tool| view! { <Fact says=tool_named(&tool) /> })}
        <pre class="po-wait-what" dir="auto" tabindex="0">{text}</pre>
        <div class="po-now-does">{answer}</div>
        <Origin session=session from=plan />
    };
    let since = it.requested_at.timestamp_millis();
    view! {
        <Row title=title tone=Signal::stored(tone) trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=since /> })
            facts=ViewFnOnce::from(move || facts) />
    }
}

#[component]
pub fn StoppedOnes(
    #[prop(into)] all: Signal<Vec<Stopped>>,
    #[prop(into)] runner: Signal<RunnerState>,
    again: Callback<()>,
) -> impl IntoView {
    let row = move |it: Stopped| match it {
        Stopped::Plan(it) => view! { <Plan it=*it runner=runner again=again /> }.into_any(),
        Stopped::Request(it, from) => view! { <Lost it=*it from=from again=again /> }.into_any(),
    };
    view! { <Rows label=tr!("front.now.stopped")><Each of=all row=row /></Rows> }
}

fn drawing_of(kind: ThinkingKind) -> (Icon, String) {
    match kind {
        ThinkingKind::Rfc => (
            Concept::Proposals.icon(),
            tr!("nomenclature.proposals.singular"),
        ),
        ThinkingKind::Decision => (
            Concept::Decisions.icon(),
            tr!("nomenclature.decisions.singular"),
        ),
        ThinkingKind::NoteReview => (Concept::Notes.icon(), tr!("front.now.readAgain")),
        ThinkingKind::Alert => (lu::LuBellRing, tr!("front.now.alert")),
    }
}

/// Nobody is stopped by it: a proposal, a decision to take, a note that may be out of date, an alert.
#[component]
pub fn ToRead(#[prop(into)] all: Signal<Vec<ThinkingItem>>, again: Callback<()>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let row = move |it: ThinkingItem| {
        let (drawing, kind) = drawing_of(it.kind);
        let id: Option<Uuid> = it.id.parse().ok();
        let page = match it.kind {
            ThinkingKind::Rfc => Some(Concept::Proposals),
            ThinkingKind::Decision => Some(Concept::Decisions),
            ThinkingKind::NoteReview => Some(Concept::Notes),
            ThinkingKind::Alert => None,
        };
        let href = page.zip(id).map(|(page, id)| here.one(page, id));
        let decides = move |id: Uuid, status: DecisionStatus| {
            move || change_status(notices, id, status.clone(), || ())
        };
        let seen = move |id: Uuid| {
            move || {
                leptos::task::spawn_local(async move {
                    let at = format!("/api/alerts/{id}/acknowledge");
                    match api::change(Method::POST, &at, Some(&json!({}))).await {
                        Ok(()) => notices.done(tr!("front.now.acknowledged")),
                        Err(why) => notices.failed(why.said()),
                    }
                    again.run(());
                });
            }
        };
        let actions = id.map(|id| match it.kind {
            ThinkingKind::Rfc => vec![],
            ThinkingKind::Decision => vec![
                Action::new(
                    tr!("front.now.accept"),
                    lu::LuCheck,
                    decides(id, DecisionStatus::Accepted),
                ),
                Action::new(
                    tr!("front.now.reject"),
                    lu::LuX,
                    decides(id, DecisionStatus::Deprecated),
                ),
            ],
            ThinkingKind::NoteReview => vec![Action::new(
                tr!("siteKnowledge.notes.confirm"),
                lu::LuCheck,
                move || confirm(notices, id, move || again.run(())),
            )],
            ThinkingKind::Alert => vec![Action::new(
                tr!("front.now.acknowledge"),
                lu::LuCheck,
                seen(id),
            )],
        });
        let actions = actions.filter(|it| !it.is_empty());
        let title = words::title(&it.title).unwrap_or(it.title);
        let (since, name) = (it.since.timestamp_millis(), title.clone());
        let href = MaybeProp::derive(move || href.map(|it| it.get()));
        view! {
            <Row title=title href=href trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=since /> })
                facts=ViewFnOnce::from(move || view! { <Fact drawing=drawing says=kind /> })
                menu=ViewFnOnce::from(move || actions.map(|actions| view! { <RowMenu of=name actions=actions /> })) />
        }
    };
    view! { <Rows label=tr!("front.now.toRead")><Each of=all row=row /></Rows> }
}
