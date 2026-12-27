//! What one sees before one has said anything: what can be asked, where the work is, and what one was talking about.

use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::ConversationSeen;
use po_contract::events::EntityType;
use po_contract::plans::PlanSeen;
use po_contract::workspaces::{ProjectProfile, ProjectSeen};
use serde_json::Value;

use super::{Chat, SESSIONS, title};
use crate::api::{self, with_query};
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::Concept;
use crate::reading::{Reading, reading};
use crate::shell::{Here, PageOf};
use crate::ui::{Priority, RelativeTime, icon, shown};
use crate::{tr, trn};

/// Something that one asks often: what it is called, what it does, and how it is written.
struct Quick {
    drawing: Icon,
    label: String,
    says: String,
    prompt: String,
}

impl Quick {
    fn of(drawing: Icon, label: String, says: String, prompt: String) -> Self {
        Self {
            drawing,
            label,
            says,
            prompt,
        }
    }
}

fn next() -> Quick {
    Quick::of(
        lu::LuPlay,
        tr!("chatA-messages.welcome.actions.next.label"),
        tr!("chatA-messages.welcome.actions.next.description"),
        tr!("chatA-messages.welcome.actions.next.prompt"),
    )
}

/// Where there is code.
fn about_code() -> [Quick; 6] {
    [
        next(),
        Quick::of(
            lu::LuLightbulb,
            tr!("chatA-messages.welcome.actions.plan.label"),
            tr!("chatA-messages.welcome.actions.plan.description"),
            tr!("chatA-messages.welcome.actions.plan.prompt"),
        ),
        Quick::of(
            lu::LuZap,
            tr!("chatA-messages.welcome.actions.impact.label"),
            tr!("chatA-messages.welcome.actions.impact.description"),
            tr!("chatA-messages.welcome.actions.impact.prompt"),
        ),
        Quick::of(
            lu::LuBuilding,
            tr!("chatA-messages.welcome.actions.arch.label"),
            tr!("chatA-messages.welcome.actions.arch.description"),
            tr!("chatA-messages.welcome.actions.arch.prompt"),
        ),
        Quick::of(
            lu::LuSearch,
            tr!("chatA-messages.welcome.actions.search.label"),
            tr!("chatA-messages.welcome.actions.search.description"),
            tr!("chatA-messages.welcome.actions.search.prompt"),
        ),
        Quick::of(
            lu::LuChartColumn,
            tr!("chatA-messages.welcome.actions.roadmap.label"),
            tr!("chatA-messages.welcome.actions.roadmap.description"),
            tr!("chatA-messages.welcome.actions.roadmap.prompt"),
        ),
    ]
}

/// Where there is none: what one prepares, follows, and decided.
fn about_life() -> [Quick; 6] {
    [
        Quick::of(
            lu::LuCalendarCheck,
            tr!("chatA-messages.welcome.actions.prepare.label"),
            tr!("chatA-messages.welcome.actions.prepare.description"),
            tr!("chatA-messages.welcome.actions.prepare.prompt"),
        ),
        Quick::of(
            lu::LuListChecks,
            tr!("chatA-messages.welcome.actions.track.label"),
            tr!("chatA-messages.welcome.actions.track.description"),
            tr!("chatA-messages.welcome.actions.track.prompt"),
        ),
        Quick::of(
            lu::LuRotateCcw,
            tr!("chatA-messages.welcome.actions.resume.label"),
            tr!("chatA-messages.welcome.actions.resume.description"),
            tr!("chatA-messages.welcome.actions.resume.prompt"),
        ),
        Quick::of(
            lu::LuScale,
            tr!("chatA-messages.welcome.actions.decided.label"),
            tr!("chatA-messages.welcome.actions.decided.description"),
            tr!("chatA-messages.welcome.actions.decided.prompt"),
        ),
        Quick::of(
            lu::LuTrendingUp,
            tr!("chatA-messages.welcome.actions.standing.label"),
            tr!("chatA-messages.welcome.actions.standing.description"),
            tr!("chatA-messages.welcome.actions.standing.prompt"),
        ),
        next(),
    ]
}

/// How long ago, inside a sentence.
fn since(ms: i64) -> String {
    let minutes = ((Moment::now().ms - ms as f64) / 60_000.0).max(0.0) as i64;
    match (minutes, minutes / 60, minutes / 1440) {
        (0, ..) => tr!("chatA-messages.welcome.time.now"),
        (_, 0, _) => tr!("chatA-messages.welcome.time.minutes", count = minutes),
        (_, hours, 0) => tr!("chatA-messages.welcome.time.hours", count = hours),
        (.., days @ ..30) => tr!("chatA-messages.welcome.time.days", count = days),
        (.., days) => tr!("chatA-messages.welcome.time.months", count = days / 30),
    }
}

/// The first of a list, and how many there are.
fn first_of<T>(
    here: Here,
    of: EntityType,
    at: &'static str,
    kept: &'static [(&'static str, &'static str)],
    project: Memo<Option<ProjectSeen>>,
) -> Reading<PageOf<T>>
where
    T: serde::de::DeserializeOwned + Clone + PartialEq + Send + Sync + 'static,
{
    let live = live::using();
    reading(move || {
        live.follow(of.clone());
        let project = project.read();
        let (slug, id) = (
            here.slug.get(),
            project.as_ref().map(|it| it.id.to_string()),
        );
        let mut query: Vec<_> = kept.iter().map(|(name, it)| (*name, Some(*it))).collect();
        query.push(match (&id, at) {
            (None, _) => ("workspace_slug", Some(&*slug)),
            // The conversations know a project by its address.
            (Some(_), SESSIONS) => ("project_slug", project.as_ref().map(|it| &*it.slug)),
            (Some(id), _) => ("project_id", Some(&**id)),
        });
        let at = with_query(at, &query);
        async move { api::get(&at).await }
    })
}

#[component]
pub fn Welcome(text: RwSignal<String>) -> impl IntoView {
    let (chat, here) = (Chat::using(), Here::using());
    let project = Memo::new(move |_| {
        let chosen = chat.scope.get();
        let all = here.projects.ready()?;
        all.into_iter().find(|it| it.id.to_string() == chosen)
    });
    let is_about_code = Memo::new(move |_| match &*project.read() {
        Some(it) => it.profile == ProjectProfile::Software,
        None => here.projects.ready().is_none_or(|all| {
            all.is_empty() || all.iter().any(|it| it.profile == ProjectProfile::Software)
        }),
    });
    let quick = move |it: Quick| {
        let press = move |_| {
            text.set(it.prompt.clone());
            chat.writes.notify();
        };
        view! {
            <button type="button" class="po-quick-one" on:click=press>
                {icon(it.drawing)}<span><b>{it.label}</b><small>{it.says}</small></span>
            </button>
        }
    };
    let all = move || match is_about_code.get() {
        true => about_code().map(quick).collect_view(),
        false => about_life().map(quick).collect_view(),
    };

    let plans: Reading<PageOf<PlanSeen>> = first_of(
        here,
        EntityType::Plan,
        "/api/plans",
        &[
            ("status", "draft,in_progress"),
            ("limit", "1"),
            ("sort_by", "priority"),
            ("sort_order", "desc"),
        ],
        project,
    );
    let notes: Reading<PageOf<Value>> = first_of(
        here,
        EntityType::Note,
        "/api/notes",
        &[("status", "active"), ("limit", "1")],
        project,
    );
    let doubtful: Reading<PageOf<Value>> = first_of(
        here,
        EntityType::Note,
        "/api/notes",
        &[("status", "needs_review,stale"), ("limit", "1")],
        project,
    );
    let last: Reading<PageOf<ConversationSeen>> = first_of(
        here,
        EntityType::ChatSession,
        SESSIONS,
        &[("limit", "5")],
        project,
    );
    let synced = move || {
        let last = match &*project.read() {
            Some(it) => it.last_synced,
            None => here
                .projects
                .ready()?
                .into_iter()
                .filter_map(|it| it.last_synced)
                .max(),
        };
        last.map(|it| it.timestamp_millis())
    };
    let named = move || match &*project.read() {
        Some(it) => it.name.clone(),
        None => tr!("chatA-messages.welcome.projectStatus"),
    };
    let link = move |to: Concept, drawing: Icon, tone: &'static str, says: String| {
        view! { <a class=format!("po-stand {tone}") href=move || to.at(&here.slug.read())>{icon(drawing)}<span>{says}</span></a> }
    };
    let stands = move || {
        let plans = plans.ready().map(|it| it.total).filter(|n| *n > 0);
        let plans = plans.map(|n| {
            let says = trn!(
                "chatA-messages.welcome.activePlanOne",
                "chatA-messages.welcome.activePlanMany",
                n
            );
            link(Concept::Plans, Concept::Plans.icon(), "", says)
        });
        let doubtful = doubtful.ready().map(|it| match it.total {
            0 => link(
                Concept::Notes,
                lu::LuCheck,
                "po-stand--well",
                tr!("chatA-messages.welcome.allClear"),
            ),
            n => link(
                Concept::Notes,
                lu::LuSearch,
                "po-stand--look",
                tr!("chatA-messages.welcome.toReview", count = n),
            ),
        });
        let notes = notes.ready().map(|it| it.total).filter(|n| *n > 0);
        let notes = notes.map(|n| {
            let says = trn!(
                "chatA-messages.welcome.notesOne",
                "chatA-messages.welcome.notesMany",
                n
            );
            link(
                Concept::Notes,
                Concept::Notes.icon(),
                "po-stand--well",
                says,
            )
        });
        let synced = synced().map(|ms| view! {
            <p class="po-stand" title=in_full(&Moment::at(ms))>{icon(lu::LuRefreshCw)}<span>{tr!("chatA-messages.welcome.synced", when = since(ms))}</span></p>
        });
        view! { {plans}{doubtful}{notes}{synced} }
    };
    let top = move || {
        let it = plans.ready()?.items.into_iter().next()?;
        let to = Concept::Plans.one_at(&here.slug.get(), &it.id.to_string());
        Some(view! {
            <a class="po-stand po-stand--plan" href=to>{icon(lu::LuClock)}<bdi>{it.title.clone()}</bdi>{shown(&it.status)}<Priority of=Some(it.priority) /></a>
        })
    };
    let recent = move || {
        let all = last.ready()?.items;
        let one = move |it: ConversationSeen| {
            let (id, ms) = (it.session.id, it.session.updated_at.timestamp_millis());
            view! {
                <li><button type="button" on:click=move |_| chat.opens(id)>
                    {icon(lu::LuMessageCircle)}<bdi>{title(&it)}</bdi><RelativeTime ms=ms />
                </button></li>
            }
        };
        (!all.is_empty()).then(|| {
            view! {
                <section>
                    <h3>{tr!("chatA-messages.welcome.recent")}</h3>
                    <ul class="po-recent">{all.into_iter().map(one).collect_view()}</ul>
                </section>
            }
        })
    };
    view! {
        <div class="po-welcome">
            <header><h2>{tr!("chatA-messages.welcome.title")}</h2><p>{tr!("chatA-messages.welcome.subtitle")}</p></header>
            <section>
                <h3>{tr!("chatA-messages.welcome.quickActions")}</h3>
                <div class="po-quick">{all}</div>
            </section>
            <section>
                <h3>{named}</h3>
                <div class="po-stands">{stands}{top}</div>
            </section>
            {recent}
        </div>
    }
}
