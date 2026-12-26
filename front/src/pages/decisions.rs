use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::decisions::{DecisionChange, DecisionNode, DecisionStatus};
use po_contract::events::EntityType;
use uuid::Uuid;

use crate::address::{keep, settle};
use crate::api::{self, with_query};
use crate::live;
use crate::moment::{Moment, Recency, by_recency};
use crate::nav::Concept;
use crate::reading::{Known, Reading, Shape, reading};
use crate::shell::Here;
use crate::ui::{
    Action, Choice, Each, Empty, Explained, Fact, FilterBar, ListGroup, Notices, Page,
    RelativeTime, Row, RowMenu, RowsToCome, Select, Status, StatusChoice, TryAgain, use_notices,
    words,
};
use crate::{tr, trn};

/// How many are read at once.
const AT_ONCE: usize = 100;
/// The filter that keeps everything.
const ALL: &str = "";

impl Known for DecisionNode {
    fn id(&self) -> Uuid {
        self.id
    }
}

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
    keep([("q", looked_for), ("status", status), ("project", project)]);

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

    // In groups, by how long ago.
    let groups = Memo::new(move |_| {
        let now = Moment::now();
        let when =
            |it: &DecisionNode| Recency::of(&Moment::at(it.decided_at.timestamp_millis()), &now);
        by_recency(shown().unwrap_or_default(), when)
    });
    let of = move |recency: Recency| {
        Signal::derive(move || {
            let groups = groups.read();
            let known = groups.iter().find(|(it, _)| *it == recency);
            known.map(|(_, items)| items.clone()).unwrap_or_default()
        })
    };
    let recencies = move || -> Vec<Recency> { groups.read().iter().map(|(it, _)| *it).collect() };
    let row = move |it: DecisionNode| view! { <DecisionRow decision=it found=found /> };
    let there_may_be_more =
        Memo::new(move |_| found.ready().is_some_and(|all| all.len() >= most.get()));
    let shape = Memo::new(move |_| {
        let nothing = groups.read().is_empty() && !there_may_be_more.get();
        found.state.with(|answer| Shape::of(answer, |_| nothing))
    });
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=6 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| found.again());
            view! { <TryAgain title=tr!("siteKnowledge.decisions.loadFailed") why=why again=again /> }.into_any()
        }
        Shape::Nothing => {
            let anything = !on.read().is_empty() || !looked_for.read().is_empty();
            nothing(anything, &here.slug.read(), everything_again)
        }
        Shape::Something => view! {
            <For each=recencies key=|it| *it let(recency)>
                <ListGroup title=recency.title() count=Signal::derive(move || of(recency).read().len())>
                    <Each of=of(recency) row=row />
                </ListGroup>
            </For>
            <Show when=move || there_may_be_more.get()>
                <button type="button" class="vw-bouton po-more" on:click=move |_| most.update(|n| *n += AT_ONCE)>
                    {tr!("ui.loadMore.more")}
                </button>
            </Show>
        }
        .into_any(),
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
        <Row title=title href=here.one(Concept::Decisions, id)
            says=words::preview(&decision.description)
            tone=Signal::derive(move || status.read().tone())
            over=Signal::derive(move || *status.read() == DecisionStatus::Superseded)
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
            facts=ViewFnOnce::from(facts)
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![delete] /> }) />
    }
}
