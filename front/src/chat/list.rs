//! The conversations: the latest first, by day, and what each does now. One looks for what was said in them.

use leptos::prelude::*;
use po_contract::conversations::{ConversationSeen, Found};
use po_contract::events::EntityType;
use uuid::Uuid;

use super::doing::{self, Now};
use super::heard::Sought;
use super::row::{Providers, Row};
use super::{Chat, SESSIONS, bare, storage};
use crate::address::settle;
use crate::api::{self, with_query};
use crate::moment::{Moment, Recency, by_recency};
use crate::nav::Concept;
use crate::reading::{Answer, Known, Shape, reading};
use crate::shell::{Here, listed_at};
use crate::talk::transcript::Voice;
use crate::ui::{Choice, Empty, FilterBar, More, RelativeTime, RowsToCome, Select, TryAgain, icon};
use crate::{tr, trn};

impl Known for ConversationSeen {
    fn id(&self) -> Uuid {
        self.session.id
    }
}

/// So many at once: the next ones come when one goes down.
const AT_ONCE: usize = 30;
const OPENED_BY_OTHERS: &str = "po.chat.opened-by-agents";

#[component]
pub fn List() -> impl IntoView {
    let here = Here::using();
    let (typed, words) = (RwSignal::new(String::new()), RwSignal::new(String::new()));
    settle(typed, words);
    let (project, subject) = (RwSignal::new(String::new()), RwSignal::new(String::new()));
    // Those that an agent or a run opened are many: they are under the one that they come from until one asks for them.
    let kept = storage().and_then(|it| it.get_item(OPENED_BY_OTHERS).ok()?);
    let others = RwSignal::new(kept.as_deref() == Some("1"));
    Effect::new(move |before: Option<()>| {
        let kept = if others.get() { "1" } else { "0" };
        if let (Some(()), Some(storage)) = (before, storage()) {
            let _ = storage.set_item(OPENED_BY_OTHERS, kept);
        }
    });

    let list = listed_at::<ConversationSeen>(AT_ONCE, vec![EntityType::ChatSession], move || {
        let (project, subject) = (project.get(), subject.get());
        let plan = subject.strip_prefix("plan:").unwrap_or_default();
        let slug = match (&*project, plan) {
            ("", "") => here.slug.get(),
            _ => String::new(),
        };
        let others = if others.get() { "true" } else { "" };
        let query = vec![
            ("workspace_slug", slug),
            ("project_slug", project),
            ("plan_id", plan.to_string()),
            ("include_detached", others.to_string()),
        ];
        (SESSIONS.to_string(), query)
    });

    provide_context(Providers(reading(|| api::get("/api/chat/providers"))));
    let now: Now = RwSignal::new(Default::default());
    Effect::new(move |_| {
        if let Answer::Ready(pages) = &*list.state.read() {
            let all = pages.items.iter();
            let all = all.map(|it| (it.session.id, it.session.activity.as_ref()));
            doing::learns(now, all);
        }
    });
    doing::stays_true(now);

    // What the last ones are about: one keeps those of a plan, or of a proposal.
    let about = subjects(here);
    let projects = Signal::derive(move || {
        let all = here.projects.ready().unwrap_or_default().into_iter();
        let all = all.map(|it| Choice::new(it.slug, it.name));
        with_all(tr!("front.chat.list.allProjects"), all)
    });
    let on = Signal::derive(move || {
        let named = |choices: Vec<Choice>, value: String| {
            let mut all = choices.into_iter();
            let found = all.find(|it| !value.is_empty() && it.value == value);
            found.map(|it| it.label)
        };
        let all = [
            named(projects.get(), project.get()),
            named(about.get(), subject.get()),
            others.get().then(|| tr!("front.chat.list.others")),
        ];
        all.into_iter().flatten().collect::<Vec<_>>()
    });
    let clear = Callback::new(move |()| {
        project.set(String::new());
        subject.set(String::new());
        others.set(false);
    });
    view! {
        <div class="po-chats">
            <FilterBar words=typed hint=tr!("front.chat.list.search") on=on on_clear=clear>
                <Select label=tr!("nav.concepts.projects") choices=projects value=project />
                <Show when=move || { about.read().len() > 1 }>
                    <Select label=tr!("front.chat.list.about") choices=about value=subject />
                </Show>
                <label class="po-switch-line">
                    <input type="checkbox" prop:checked=others on:change=move |event| others.set(event_target_checked(&event)) />
                    {tr!("front.chat.list.others")}
                </label>
            </FilterBar>
            <div class="po-chats-all">
                {move || match words.read().trim().is_empty() {
                    true => view! { <ByDay list=list now=now rfc=subject /> }.into_any(),
                    false => view! { <Said words=words project=project /> }.into_any(),
                }}
            </div>
        </div>
    }
}

fn with_all(all: String, those: impl Iterator<Item = Choice>) -> Vec<Choice> {
    std::iter::once(Choice::new("", all)).chain(those).collect()
}

fn subjects(here: Here) -> Signal<Vec<Choice>> {
    let live = crate::live::using();
    let last = reading(move || {
        live.follow(EntityType::ChatSession);
        let slug = here.slug.get();
        let at = with_query(
            SESSIONS,
            &[("workspace_slug", Some(&slug)), ("limit", Some("100"))],
        );
        async move { api::get::<crate::shell::PageOf<ConversationSeen>>(&at).await }
    });
    Signal::derive(move || {
        let mut all: Vec<Choice> = Vec::new();
        for it in last.ready().map(|it| it.items).unwrap_or_default() {
            let plans = it.linked_plans.into_iter().map(|it| ("plan", it));
            let rfcs = it.linked_rfcs.into_iter().map(|it| ("rfc", it));
            for (kind, it) in plans.chain(rfcs) {
                let value = format!("{kind}:{}", it.id);
                if all.iter().all(|known| known.value != value) {
                    all.push(Choice::new(value, it.title));
                }
            }
        }
        with_all(tr!("front.chat.list.allSubjects"), all.into_iter())
    })
}

#[component]
fn ByDay(
    list: crate::reading::Paged<ConversationSeen>,
    now: Now,
    /// `rfc:…`: the server does not keep those of a proposal by itself.
    rfc: RwSignal<String>,
) -> impl IntoView {
    let shape = Memo::new(move |_| list.state.with(|s| Shape::of(s, |it| it.items.is_empty())));
    // Which are there, and in what order. What each says is read by its own row: one that changes does not draw the others
    // again, nor closes what one opened in them.
    let days = Memo::new(move |_| {
        let Answer::Ready(pages) = &*list.state.read() else {
            return Vec::new();
        };
        let (rfc, today) = (rfc.read(), Moment::now());
        let rfc = rfc.strip_prefix("rfc:");
        let is_about = |it: &&ConversationSeen| {
            rfc.is_none_or(|rfc| it.linked_rfcs.iter().any(|it| it.id.to_string() == rfc))
        };
        let all = pages.items.iter().filter(is_about);
        let all: Vec<_> = all
            .map(|it| (it.session.id, it.session.updated_at.timestamp_millis()))
            .collect();
        let days = by_recency(all, |it| Recency::of(&Moment::at(it.1), &today));
        let ids = |all: Vec<(Uuid, i64)>| all.into_iter().map(|it| it.0).collect::<Vec<_>>();
        days.into_iter()
            .map(|(day, all)| (day, ids(all)))
            .collect::<Vec<_>>()
    });
    let of_a_day = move |day: Recency| {
        let ids = Memo::new(move |_| {
            let days = days.read();
            let found = days.iter().find(|it| it.0 == day);
            found.map(|it| it.1.clone()).unwrap_or_default()
        });
        view! {
            <section class="po-chats-day">
                <h3>{day.title()}<span>{move || ids.read().len()}</span></h3>
                <ul>
                    <For each=move || ids.get() key=|id| *id let(id)>
                        <Row id=id list=list now=now />
                    </For>
                </ul>
            </section>
        }
    };
    move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| list.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing => view! { <Empty title=tr!("front.chat.none") /> }.into_any(),
        Shape::Something => view! {
            <For each=move || days.get() key=|it| it.0 let(it)>{of_a_day(it.0)}</For>
            <Show when=move || list.state.with(|it| matches!(it, Answer::Ready(it) if it.items.len() < it.total))>
                <More list=list />
            </Show>
        }
        .into_any(),
    }
    }
}

/// Where some words were said, and what was said around them.
#[component]
fn Said(words: RwSignal<String>, project: RwSignal<String>) -> impl IntoView {
    const AT_MOST: &str = "15";
    /// So many are shown of one conversation: the others are there when it is open.
    const OF_ONE: usize = 3;
    let chat = Chat::using();
    let found = reading(move || {
        let (words, project) = (words.get(), project.get());
        let project = (!project.is_empty()).then_some(&*project);
        let query = [
            ("q", Some(words.trim())),
            ("project_slug", project),
            ("limit", Some(AT_MOST)),
        ];
        let at = with_query("/api/chat/search", &query);
        async move { api::get::<Vec<Found>>(&at).await }
    });
    let one = move |it: Found| {
        let Ok(id) = it.session_id.parse::<Uuid>() else {
            return None;
        };
        let named = it.session_title.filter(|it| !it.trim().is_empty());
        let named = named.map(|it| bare(&it));
        let named = named.unwrap_or_else(|| {
            tr!(
                "siteRest.sessions.untitled",
                id = it.session_id.chars().take(8).collect::<String>()
            )
        });
        let many = it.hits.len();
        let hits = it.hits.into_iter().take(OF_ONE).map(move |hit| {
            let person = hit.role == "user";
            let who = if person {
                tr!("front.chat.user")
            } else {
                tr!("front.chat.assistant")
            };
            let to = Sought {
                at: hit.created_at * 1_000,
                voice: if person { Voice::Person } else { Voice::Assistant },
                words: hit.content_snippet.clone(),
            };
            view! {
                <li>
                    <button type="button" class="po-found-hit" on:click=move |_| chat.opens_at(id, to.clone())>
                        <span dir="auto">{hit.content_snippet}</span>
                        <small>
                            <b class:po-found-mine=person>{who}</b>
                            <RelativeTime ms=hit.created_at * 1000 />
                        </small>
                    </button>
                </li>
            }
        });
        let hits = hits.collect_view();
        let more = many.saturating_sub(OF_ONE);
        let place = it.workspace_slug.or(it.project_slug);
        Some(view! {
            <li class="po-found">
                <button type="button" class="po-found-one" on:click=move |_| chat.opens(id)>
                    <bdi>{named}</bdi>
                    <small>
                        <span>{trn!("siteRest.sessions.matches.one", "siteRest.sessions.matches.other", many)}</span>
                        {place.map(|place| view! { <span>{icon(Concept::Projects.icon())}{place}</span> })}
                    </small>
                </button>
                <ul>{hits}</ul>
                {(more > 0).then(|| view! {
                    <button type="button" class="po-found-more" on:click=move |_| chat.opens(id)>
                        "+"{trn!("siteRest.sessions.moreMatches.one", "siteRest.sessions.moreMatches.other", more)}
                    </button>
                })}
            </li>
        })
    };
    move || {
        match found.get() {
        Answer::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| found.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Answer::Ready(all) if all.is_empty() => {
            let title = tr!("siteRest.sessions.noResults", query = words.get_untracked().trim());
            view! { <Empty title=title /> }.into_any()
        }
        Answer::Ready(all) => view! {
            <section class="po-chats-day">
                <h3>{trn!("siteRest.sessions.sessionsFound.one", "siteRest.sessions.sessionsFound.other", all.len())}</h3>
                <ul>{all.into_iter().filter_map(one).collect_view()}</ul>
            </section>
        }
        .into_any(),
    }
    }
}
