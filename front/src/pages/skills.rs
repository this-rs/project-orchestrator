//! The skills of a workspace: what is known together, and comes up by itself. Those that other projects show are beside.

mod catalogue;
mod manage;
mod write;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::skills::{SkillChange, SkillSeen, SkillStatus};
use uuid::Uuid;

use self::catalogue::Catalogue;
use self::write::{Bring, Write};
use super::notes::{Tags, with_all};
use super::plans::{ALL, InProject};
use super::proposals::OfProject;
use crate::address::{keep, settle};
use crate::api;
use crate::nav::{self, Concept};
use crate::reading::{Answer, Paged};
use crate::shell::{Here, listed};
use crate::ui::{
    Action, Choice, Empty, Explained, Fact, FilterBar, Listing, Notices, Page, RelativeTime,
    RemoveAll, Row, RowMenu, RowsToCome, Select, Selection, Status, StatusChoice, Tick, Tone,
    TryAgain, icon, percent, use_notices,
};
use crate::{tr, trn};

pub use self::manage::Skills as ManageSkills;
pub use self::write::{Rewrite, Template};

/// How many are read at once.
const AT_ONCE: usize = 50;
/// In the address: one looks at what the other projects show.
const SHARED: &str = "shared";

pub fn at(id: Uuid) -> String {
    format!("/api/skills/{id}")
}

/// How alive it is, in a word.
pub fn energy(share: f64) -> (Tone, String) {
    match share {
        0.7.. => (Tone::Success, tr!("siteRest.metrics.level.high")),
        0.3.. => (Tone::Warning, tr!("siteRest.metrics.level.medium")),
        _ => (Tone::Muted, tr!("siteRest.metrics.level.low")),
    }
}

/// How much it holds together, in a word.
pub fn cohesion(share: f64) -> (Tone, String) {
    match share {
        0.5.. => (Tone::Success, tr!("siteRest.metrics.level.strong")),
        _ => (Tone::Neutral, tr!("siteRest.metrics.level.weak")),
    }
}

/// How much one can count on it, in a word.
pub fn rate(share: f64) -> (Tone, String) {
    match share {
        0.7.. => (Tone::Success, tr!("siteRest.metrics.level.good")),
        0.4.. => (Tone::Warning, tr!("siteRest.metrics.level.fair")),
        _ => (Tone::Danger, tr!("siteRest.metrics.level.poor")),
    }
}

/// Changes one, and says so. The list and the page of one use it.
pub fn change(
    notices: Notices,
    id: Uuid,
    change: SkillChange,
    done: String,
    then: impl FnOnce() + 'static,
) {
    leptos::task::spawn_local(async move {
        match api::change(Method::PUT, &at(id), Some(&change)).await {
            Ok(()) => notices.done(done),
            Err(why) => notices.failed(why.said()),
        }
        then();
    });
}

pub fn stands(notices: Notices, id: Uuid, status: SkillStatus, then: impl FnOnce() + 'static) {
    let to = SkillChange {
        status: Some(status),
        ..Default::default()
    };
    let done = tr!("siteSkills.common.statusChanged", status = status.word());
    change(notices, id, to, done, then);
}

/// It goes, or it is put away: both ask first. What is done once it is, comes with it.
pub fn ends(
    notices: Notices,
    skill: &SkillSeen,
    archived: impl Fn() + Copy + Send + Sync + 'static,
    deleted: impl Fn() + Copy + Send + Sync + 'static,
) -> Vec<Action> {
    let id = skill.heading.id;
    let mut all = Vec::new();
    if skill.status != SkillStatus::Archived {
        let archive = move || stands(notices, id, SkillStatus::Archived, archived);
        all.push(
            Action::new(tr!("front.skills.archive"), lu::LuArchive, archive).once_sure(
                tr!("front.skills.archiveTitle"),
                tr!("front.skills.archiveDescription"),
            ),
        );
    }
    let delete = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("siteSkills.skills.deleted"));
                    deleted();
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let name = skill.heading.name.clone();
    all.push(
        Action::new(tr!("siteSkills.common.delete"), lu::LuTrash2, delete).once_sure(
            tr!("siteSkills.skills.deleteTitle"),
            tr!("siteSkills.skills.deleteDescription", name = name),
        ),
    );
    all
}

/// Mine, or those that the others show.
#[component]
fn Views(view: RwSignal<String>) -> impl IntoView {
    let way = |value: &'static str, says: String| {
        let is_it = move || *view.read() == value;
        view! {
            <button type="button" aria-pressed=move || is_it().to_string() on:click=move |_| view.set(value.to_string())>{says}</button>
        }
    };
    view! {
        <div class="po-views" role="group" aria-label=tr!("siteSkills.skills.tabs.label")>
            {way("", tr!("siteSkills.skills.tabs.mine"))}
            {way(SHARED, tr!("siteSkills.skills.tabs.catalog"))}
        </div>
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Doing {
    Writing,
    Bringing,
}

// Do not mount editors or issue a project-specific request before the workspace is known.
// A project leaving the workspace also retires any of its open forms.
pub(super) fn with_projects<V: IntoView + 'static>(
    show: impl Fn(Vec<Uuid>) -> V + Send + 'static,
) -> impl IntoView {
    let here = Here::using();
    let scope = Memo::new(move |_| match here.projects.get() {
        Answer::Ready(all) => Answer::Ready(all.into_iter().map(|p| p.id).collect::<Vec<_>>()),
        Answer::Waiting => Answer::Waiting,
        Answer::Failed(why) => Answer::Failed(why),
    });
    let retry = Callback::new(move |()| here.projects.again());
    move || match scope.get() {
        Answer::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Answer::Failed(why) => {
            let title = tr!("projects.common.failedTitle");
            view! { <TryAgain title=title why=why again=retry /> }.into_any()
        }
        Answer::Ready(projects) => show(projects).into_any(),
    }
}

fn known_project(chosen: &str, projects: &[Uuid]) -> bool {
    chosen.is_empty() || projects.iter().any(|id| id.to_string() == chosen)
}

#[component]
pub fn Skills() -> impl IntoView {
    let here = Here::using();
    let query = use_query_map();
    with_projects(move |projects| {
        // GET /api/skills gives project_id precedence over workspace_slug.
        let valid = Memo::new(move |_| {
            let chosen = query.read().get("project").unwrap_or_default();
            known_project(&chosen, &projects)
        });
        let unavailable = move || {
            view! {
                <Empty title=tr!("forms.noProject") action=ViewFnOnce::from(move || view! {
                    <a class="vw-bouton" href=move || nav::explore_skills(&here.slug.read())>{tr!("siteSkills.common.clear")}</a>
                }) />
            }
        };
        view! { <Show when=move || valid.get() fallback=unavailable><Explorer /></Show> }
    })
}

#[component]
fn Explorer() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, status, project, view) = (kept("q"), kept("status"), kept("project"), kept("view"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([
        ("q", looked_for),
        ("status", status),
        ("project", project),
        ("view", view),
    ]);
    let shared = Memo::new(move |_| *view.read() == SHARED);

    let statuses = SkillStatus::ALL.map(|it| Choice::new(it.to_string(), it.word()));
    let statuses = StoredValue::new(with_all(tr!("siteSkills.common.allStatuses"), statuses));
    let on = Signal::derive(move || {
        let of_project = here.project_named(&project.read()).into_iter();
        let status: Option<SkillStatus> = status.read().parse().ok();
        of_project
            .chain(status.map(|status| status.word()))
            .collect::<Vec<_>>()
    });
    let clear = Callback::new(move |()| {
        for filter in [status, project] {
            filter.set(ALL.to_string());
        }
    });
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };
    let skills: Paged<SkillSeen> = listed("/api/skills", AT_ONCE, EntityType::Skill, move || {
        vec![
            ("search", looked_for.read().trim().to_string()),
            ("status", status.get()),
            ("project_id", project.get()),
            ("sort_by", "status".to_string()),
        ]
    });
    let count = Signal::derive(move || skills.total().filter(|_| !shared.get()));
    let doing = RwSignal::new(None::<Doing>);
    let no_project = Memo::new(move |_| here.projects.ready().is_some_and(|all| all.is_empty()));
    let does = move |what, drawing, says: String, first: bool| {
        view! {
            <button type="button" class="vw-bouton" class=("vw-bouton--primaire", first) on:click=move |_| doing.set(Some(what))>
                {icon(drawing)}{says}
            </button>
        }
    };
    let actions = move || {
        let bring = tr!("siteSkills.common.import");
        let write = tr!("siteSkills.skills.newSkill");
        (!shared.get() && !no_project.get()).then(|| {
            view! {
                <span class="po-page-does">
                    {does(Doing::Bringing, lu::LuUpload, bring, false)}
                    {does(Doing::Writing, lu::LuPlus, write, true)}
                </span>
            }
        })
    };
    let nothing = ViewFn::from(move || {
        if no_project.get() {
            return view! {
                <Empty title=tr!("siteSkills.common.noProjects") says=tr!("siteSkills.skills.noProjectsHint") />
            }
            .into_any();
        }
        if looked_for.read().trim().is_empty() && status.read().is_empty() {
            let write = Callback::new(move |()| doing.set(Some(Doing::Writing)));
            return view! {
                <write::ToBeFound chosen=project write=write found=Callback::new(move |()| skills.again()) />
            }
            .into_any();
        }
        view! {
            <Empty title=tr!("siteSkills.skills.noMatching") says=tr!("siteSkills.skills.noMatchingHint")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=everything_again>{tr!("siteSkills.common.clear")}</button>
                }) />
        }
        .into_any()
    });
    let ticked = Selection::default();
    // What one looks at changed: what was ticked before is not in sight.
    Effect::new(move |_| {
        for filter in [looked_for, status, project, view] {
            filter.track();
        }
        ticked.clear();
    });
    let removes = RwSignal::new(Vec::<Uuid>::new());
    let row =
        move |skill: SkillSeen| view! { <SkillRow skill=skill skills=skills ticked=ticked /> };
    let mine = move || {
        let nothing = nothing.clone();
        view! {
            <FilterBar words=typed hint=tr!("siteSkills.skills.searchPlaceholder") on=on on_clear=clear>
                <OfProject value=project />
                <Select label=tr!("siteSkills.common.allStatuses") choices=statuses.get_value() value=status />
            </FilterBar>
            <Listing list=skills ticked=ticked label=Concept::Skills.name() nothing=nothing row=row
                how_many=|shown, total| match shown < total {
                    true => tr!("plans.loaded", loaded = shown, total = total),
                    false => trn!("siteSkills.nouns.skill.one", "siteSkills.nouns.skill.other", total),
                }
                on_delete=Callback::new(move |ids| removes.set(ids)) />
        }
    };
    view! {
        <Page title=Concept::Skills.name() says=tr!("siteSkills.skills.description") count=count
            action=ViewFnOnce::from(move || view! {
                <a class="vw-bouton" href=move || Concept::Skills.at(&here.slug.read())>{tr!("siteSkills.skillDetail.parent.allSkills")}</a>
                <a class="vw-bouton" href=move || Concept::Skills.manage_at(&here.slug.read())>{tr!("front.catalog.manage")}</a>
                {actions}
            })
            under=ViewFnOnce::from(move || view! {
                <Explained key="skills" what=tr!("nomenclature.skills.what") why=tr!("nomenclature.skills.why")
                    different=tr!("nomenclature.skills.different") />
                <Views view=view />
            })>
            <Show when=move || shared.get() fallback=mine><Catalogue /></Show>
        </Page>
        {move || doing.get().map(|what| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { doing.set(None) });
            let chosen = project.get_untracked();
            match what {
                Doing::Writing => view! { <Write project=chosen open=open on_done=Callback::new(move |()| skills.again()) /> }.into_any(),
                Doing::Bringing => view! { <Bring project=chosen open=open /> }.into_any(),
            }
        })}
        <Show when=move || !removes.read().is_empty()>
            <RemoveAll ids=removes at=at
                title=|n| trn!("front.skills.bulkTitle.one", "front.skills.bulkTitle.other", n)
                says=|_| tr!("front.skills.bulkBody")
                gone=|n| trn!("front.skills.deletedMany.one", "front.skills.deletedMany.other", n)
                on_done=Callback::new(move |()| { ticked.clear(); skills.again(); }) />
        </Show>
    }
}

#[component]
fn SkillRow(skill: SkillSeen, skills: Paged<SkillSeen>, ticked: Selection) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = skill.heading.id;
    let choose = Callback::new(move |status: SkillStatus| {
        stands(notices, id, status, move || skills.again());
        skills.amend(id, |it| it.status = status);
    });
    let actions = ends(
        notices,
        &skill,
        move || skills.again(),
        move || skills.again(),
    );
    let members = usize::try_from(skill.note_count + skill.decision_count).unwrap_or_default();
    let used = usize::try_from(skill.activation_count).unwrap_or_default();
    let measured = |name: String, (tone, level): (Tone, String), share: f64| {
        let title = format!("{name} {}", percent(share));
        view! {
            <span class="po-fact" title=title>{name}" "<span class=format!("po-level-word {}", tone.class())>{level}</span></span>
        }
    };
    let (alive, holds) = (skill.energy, skill.cohesion);
    let (status, owner, tags) = (skill.status, skill.heading.project_id, skill.tags);
    let facts = move || {
        view! {
            <StatusChoice status=Signal::stored(status) on_choice=choose />
            {match owner {
                Some(_) => view! { <InProject id=owner /> }.into_any(),
                None => view! { <Fact says=tr!("siteSkills.common.global") /> }.into_any(),
            }}
            <Fact drawing=lu::LuNetwork says=trn!("siteSkills.nouns.member.one", "siteSkills.nouns.member.other", members) />
            {measured(tr!("siteSkills.common.energy"), energy(alive), alive)}
            {measured(tr!("siteSkills.common.cohesion"), cohesion(holds), holds)}
            {(used > 0).then(|| view! {
                <Fact drawing=lu::LuZap says=trn!("siteSkills.nouns.activation.one", "siteSkills.nouns.activation.other", used) />
            })}
            <Tags tags=tags />
        }
    };
    let ms = skill.heading.created_at.timestamp_millis();
    let (name, description) = (skill.heading.name, skill.heading.description);
    let (menu_of, tick_of) = (name.clone(), name.clone());
    view! {
        <Row title=name href=Signal::derive(move || nav::explore_skill(&here.slug.read(), id)) says=description.unwrap_or_default()
            tone=Signal::stored(status.tone()) over=Signal::stored(status == SkillStatus::Archived)
            leading=ViewFnOnce::from(move || view! {
                <Tick id=id of=tick_of selection=ticked shown=Callback::new(move |()| skills.ids()) />
            })
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
            facts=ViewFnOnce::from(facts)
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_workspace_project_or_the_unfiltered_list_can_be_explored() {
        let own = Uuid::from_u128(1);
        let other = Uuid::from_u128(2);
        assert!(known_project("", &[]));
        assert!(known_project(&own.to_string(), &[own]));
        assert!(!known_project(&other.to_string(), &[own]));
        assert!(!known_project(&own.to_string(), &[]));
        assert!(!known_project("absent", &[own]));
    }
}
