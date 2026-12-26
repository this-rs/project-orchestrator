use gloo_net::http::Method;
use gloo_timers::callback::Timeout;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::NavigateOptions;
use leptos_router::hooks::{use_location, use_navigate, use_query_map};
use po_contract::decisions::{DecisionChange, DecisionNode, DecisionStatus};
use po_contract::events::EntityType;
use uuid::Uuid;

use crate::api::{self, encoded, with_query};
use crate::live;
use crate::moment::{Moment, Recency, by_recency};
use crate::nav::Concept;
use crate::reading::{Answer, Reading, reading};
use crate::shell::Here;
use crate::ui::{
    Action, Choice, Empty, Explained, Fact, FilterBar, ListGroup, Notices, Page, RelativeTime, Row,
    RowMenu, RowsToCome, Select, Status, StatusChoice, TryAgain, use_notices, words,
};
use crate::{tr, trn};

/// How many are read at once.
const AT_ONCE: usize = 100;
/// The words are looked for once one stops typing.
const TYPING_MS: u32 = 300;
/// The filter that keeps everything.
const ALL: &str = "";

pub fn title_of(decision: &DecisionNode) -> String {
    words::title(&decision.description).unwrap_or_else(|| tr!("nomenclature.decisions.singular"))
}

/// Changes a decision, and says so. The list and the page of one use it.
pub fn change_status(
    notices: Notices,
    id: Uuid,
    status: DecisionStatus,
    failed: impl FnOnce() + 'static,
) {
    leptos::task::spawn_local(async move {
        let word = status.word();
        let change = DecisionChange {
            status: Some(status),
            ..Default::default()
        };
        match api::change(
            Method::PATCH,
            &format!("/api/decisions/{id}"),
            Some(&change),
        )
        .await
        {
            Ok(()) => notices.done(tr!("siteKnowledge.decisions.statusChanged", status = word)),
            Err(why) => {
                leptos::logging::warn!("{}", why.said());
                notices.failed(tr!("siteKnowledge.decisions.statusFailed"));
                failed();
            }
        }
    });
}

#[component]
pub fn Decisions() -> impl IntoView {
    let here = Here::using();
    let live = live::using();
    // What is looked for is in the address: one comes back to the same list, and can send it.
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, status, project) = (kept("q"), kept("status"), kept("project"));
    let looked_for = RwSignal::new(typed.get_untracked());
    let most = RwSignal::new(AT_ONCE);
    settle(typed, looked_for);
    keep_in_address([("q", looked_for), ("status", status), ("project", project)]);

    let found = reading(move || {
        live.follow(EntityType::Decision);
        let (words, project, slug) = (looked_for.get(), project.get(), here.slug.get());
        let words = if words.trim().is_empty() {
            "*".to_string()
        } else {
            words
        };
        let limit = most.get().to_string();
        let at = with_query(
            "/api/decisions/search",
            &[
                ("q", Some(&words)),
                ("limit", Some(&limit)),
                ("project_slug", Some(&*project).filter(|it| !it.is_empty())),
                ("workspace_slug", project.is_empty().then_some(&*slug)),
            ],
        );
        async move { api::get::<Vec<DecisionNode>>(&at).await }
    });
    let shown = move || {
        let status: Option<DecisionStatus> = status.read().parse().ok();
        let kept = found.ready();
        kept.map(|all| {
            let is_kept =
                |it: &DecisionNode| status.as_ref().is_none_or(|status| it.status == *status);
            all.into_iter().filter(is_kept).collect::<Vec<_>>()
        })
    };

    let statuses = DecisionStatus::ALL
        .iter()
        .map(|it| Choice::new(it.to_string(), it.word()));
    let everything = Choice::new(ALL, tr!("siteKnowledge.shared.allStatuses"));
    let statuses: Vec<_> = std::iter::once(everything).chain(statuses).collect();
    let projects = Signal::derive(move || {
        let all = Choice::new(ALL, tr!("siteKnowledge.shared.allProjects"));
        let known = here.projects.ready().unwrap_or_default();
        let known = known.into_iter().map(|it| Choice::new(it.slug, it.name));
        std::iter::once(all).chain(known).collect::<Vec<_>>()
    });
    let label_of = |among: &[Choice], value: &str| {
        let known = among.iter().find(|choice| choice.value == value);
        known.map_or(value.to_string(), |choice| choice.label.clone())
    };
    let on = {
        let statuses = statuses.clone();
        Signal::derive(move || {
            let (project, status) = (project.get(), status.get());
            let mut on = Vec::new();
            if !project.is_empty() {
                on.push(label_of(&projects.read(), &project));
            }
            if !status.is_empty() {
                on.push(label_of(&statuses, &status));
            }
            on
        })
    };
    let clear = Callback::new(move |()| {
        project.set(ALL.to_string());
        status.set(ALL.to_string());
    });
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };

    let list = move || match found.get() {
        Answer::Waiting => view! { <RowsToCome rows=6 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| found.again());
            view! { <TryAgain title=tr!("siteKnowledge.decisions.loadFailed") why=why again=again /> }.into_any()
        }
        Answer::Ready(all) => {
            let shown = shown().unwrap_or_default();
            let there_may_be_more = all.len() >= most.get();
            if shown.is_empty() && !there_may_be_more {
                let anything = !on.read().is_empty() || !looked_for.read().is_empty();
                return nothing(anything, &here.slug.read(), everything_again);
            }
            let now = Moment::now();
            let when = |it: &DecisionNode| {
                Recency::of(&Moment::at(it.decided_at.timestamp_millis()), &now)
            };
            let groups = by_recency(shown, when);
            view! {
                {groups.into_iter().map(|(recency, items)| view! {
                    <ListGroup title=recency.title() count=items.len()>
                        {items.into_iter().map(|it| view! { <DecisionRow decision=it found=found /> }).collect_view()}
                    </ListGroup>
                }).collect_view()}
                {there_may_be_more.then(|| view! {
                    <button type="button" class="vw-bouton po-more" on:click=move |_| most.update(|n| *n += AT_ONCE)>
                        {tr!("ui.loadMore.more")}
                    </button>
                })}
            }
            .into_any()
        }
    };
    let count = Signal::derive(move || shown().map(|shown| shown.len()));
    let statuses = StoredValue::new(statuses);
    view! {
        <Page title=Concept::Decisions.name() says=tr!("nomenclature.decisions.description") count=count
            under=ViewFnOnce::from(move || view! {
                <Explained key="decisions" what=tr!("nomenclature.decisions.what") why=tr!("nomenclature.decisions.why")
                    different=tr!("nomenclature.decisions.different") />
                <FilterBar words=typed hint=tr!("siteKnowledge.decisions.searchPlaceholder") on=on on_clear=clear>
                    <Show when=move || { projects.read().len() > 2 }>
                        <Select label=tr!("siteKnowledge.shared.allProjects") choices=projects value=project />
                    </Show>
                    <Select label=tr!("siteKnowledge.shared.allStatuses") choices=statuses.get_value() value=status />
                </FilterBar>
            })>
            {list}
        </Page>
    }
}

/// What is typed becomes what is looked for, a little later.
fn settle(typed: RwSignal<String>, looked_for: RwSignal<String>) {
    let waits = StoredValue::new_local(None::<Timeout>);
    Effect::new(move |before: Option<()>| {
        let words = typed.get();
        if before.is_some() {
            let later = Timeout::new(TYPING_MS, move || {
                looked_for.try_set(words);
            });
            waits.set_value(Some(later));
        }
    });
}

/// Writes what is not empty in the address, in the place of what was there.
fn keep_in_address<const N: usize>(what: [(&'static str, RwSignal<String>); N]) {
    let (go, path) = (use_navigate(), use_location().pathname);
    Effect::new(move |before: Option<()>| {
        let query: Vec<String> = what
            .iter()
            .filter(|(_, value)| !value.read().is_empty())
            .map(|(name, value)| format!("{name}={}", encoded(&value.read())))
            .collect();
        if before.is_none() {
            return;
        }
        let path = path.get_untracked();
        let path = path.strip_prefix(crate::nav::BASE).unwrap_or(&path);
        let at = format!("{path}?{}", query.join("&"));
        let options = NavigateOptions {
            replace: true,
            scroll: false,
            ..Default::default()
        };
        go(at.trim_end_matches('?'), options);
    });
}

fn nothing(
    anything_is_looked_for: bool,
    slug: &str,
    clear: impl Fn(web_sys::MouseEvent) + Send + 'static,
) -> AnyView {
    if anything_is_looked_for {
        return view! {
            <Empty title=tr!("siteKnowledge.decisions.noMatchTitle") says=tr!("siteKnowledge.decisions.noMatchDescription")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=clear>{tr!("siteKnowledge.shared.clear")}</button>
                }) />
        }
        .into_any();
    }
    // One is written where the choice is made: a task, an assistant at work. So there is where this leads.
    let tasks = Concept::Tasks.at(slug);
    view! {
        <Empty title=tr!("siteKnowledge.decisions.emptyTitle") says=tr!("siteKnowledge.decisions.emptyDescription")
            action=ViewFnOnce::from(move || view! {
                <a class="vw-bouton vw-bouton--primaire" href=tasks>{tr!("siteKnowledge.decisions.openTasks")}</a>
            }) />
    }
    .into_any()
}

#[component]
fn DecisionRow(decision: DecisionNode, found: Reading<Vec<DecisionNode>>) -> impl IntoView {
    let here = Here::using();
    let notices = use_notices();
    let id = decision.id;
    let title = title_of(&decision);
    let before = decision.status.clone();
    let status = RwSignal::new(decision.status.clone());
    let choose = Callback::new(move |chosen: DecisionStatus| {
        status.set(chosen.clone());
        let (known, before) = (chosen.clone(), before.clone());
        change_status(notices, id, chosen, move || {
            status.try_set(before);
            found.again();
        });
        found.amend(move |all| {
            if let Some(it) = all.iter_mut().find(|it| it.id == id) {
                it.status = known;
            }
        });
    });
    let delete = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &format!("/api/decisions/{id}"), None::<&()>).await {
                Ok(()) => {
                    found.amend(|all| all.retain(|it| it.id != id));
                    notices.done(tr!("siteKnowledge.decisions.deleted"));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let delete = Action::new(tr!("siteKnowledge.shared.delete"), lu::LuTrash2, delete);
    let delete = delete.once_sure(
        tr!("siteKnowledge.decisions.deleteTitle"),
        tr!("siteKnowledge.decisions.deleteDescription"),
    );
    let (chosen, aside) = (decision.chosen_option.clone(), decision.alternatives.len());
    let facts = move || {
        view! {
            <StatusChoice status=status on_choice=choose />
            {chosen.filter(|it| !it.is_empty()).map(|chosen| view! {
                <Fact drawing=lu::LuCircleCheck title=tr!("siteKnowledge.decisions.chosen", option = chosen) says=chosen.clone() />
            })}
            {(aside > 0).then(|| view! {
                <Fact says=trn!("siteKnowledge.decisions.alternatives.one", "siteKnowledge.decisions.alternatives.other", aside) />
            })}
        }
    };
    let ms = decision.decided_at.timestamp_millis();
    let menu_of = title.clone();
    view! {
        <Row title=title href=Concept::Decisions.one_at(&here.slug.read_untracked(), &id.to_string())
            says=words::preview(&decision.description)
            tone=Signal::derive(move || status.read().tone())
            over=Signal::derive(move || *status.read() == DecisionStatus::Superseded)
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
            facts=ViewFnOnce::from(facts)
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![delete] /> }) />
    }
}
