//! The personas of a workspace: who an agent can be, and what each knows first.

mod write;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::personas::{Knows, PersonaChange, PersonaSeen, PersonaStatus};
use uuid::Uuid;

use self::write::Write;
use super::notes::with_all;
use super::plans::{ALL, InProject};
use super::proposals::OfProject;
use super::skills::{cohesion, energy};
use crate::address::{keep, settle};
use crate::api;
use crate::nav::Concept;
use crate::reading::Paged;
use crate::shell::{Here, listed};
use crate::ui::{
    Action, Choice, Empty, Explained, Fact, FilterBar, HowItWorks, Listing, Notices, Page,
    RelativeTime, RemoveAll, Row, RowMenu, Select, Selection, Status, StatusChoice, Tick, Tone,
    icon, percent, use_notices,
};
use crate::{tr, trn};

pub use self::write::Rewrite;

/// How many are read at once.
const AT_ONCE: usize = 50;

pub fn at(id: Uuid) -> String {
    format!("/api/personas/{id}")
}

pub fn stands(notices: Notices, id: Uuid, status: PersonaStatus, then: impl FnOnce() + 'static) {
    let to = PersonaChange {
        status: Some(status),
        ..Default::default()
    };
    leptos::task::spawn_local(async move {
        match api::change(Method::PUT, &at(id), Some(&to)).await {
            Ok(()) => notices.done(tr!(
                "siteSkills.common.statusChanged",
                status = status.word()
            )),
            Err(why) => notices.failed(why.said()),
        }
        then();
    });
}

/// It goes, once one is sure. What is done then comes with it.
pub fn goes(
    notices: Notices,
    id: Uuid,
    name: String,
    then: impl Fn() + Copy + Send + Sync + 'static,
) -> Action {
    let title = tr!("siteSkills.personas.deleteTitle", name = name.clone());
    let delete = move || {
        let done = tr!("siteSkills.personas.toast.deleted", name = name.clone());
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(done);
                    then();
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let sure = tr!("siteSkills.personas.deleteDescription");
    Action::new(tr!("siteSkills.common.delete"), lu::LuTrash2, delete).once_sure(title, sure)
}

#[component]
pub fn Personas() -> impl IntoView {
    let here = Here::using();
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, status, project) = (kept("q"), kept("status"), kept("project"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([("q", looked_for), ("status", status), ("project", project)]);

    let statuses = PersonaStatus::ALL.map(|it| Choice::new(it.to_string(), it.word()));
    let statuses = StoredValue::new(with_all(tr!("siteSkills.common.allStatuses"), statuses));
    let on = Signal::derive(move || {
        let of_project = here.project_named(&project.read()).into_iter();
        let status: Option<PersonaStatus> = status.read().parse().ok();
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
    let personas: Paged<PersonaSeen> =
        listed("/api/personas", AT_ONCE, EntityType::Persona, move || {
            vec![
                ("search", looked_for.read().trim().to_string()),
                ("status", status.get()),
                ("project_id", project.get()),
                ("sort_by", "status".to_string()),
                ("with", "knows".to_string()),
            ]
        });
    let count = Signal::derive(move || personas.total());
    let writes = RwSignal::new(false);
    let no_project = Memo::new(move |_| here.projects.ready().is_some_and(|all| all.is_empty()));
    let new = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| writes.set(true)>
                {icon(lu::LuPlus)}{tr!("siteSkills.personas.newPersona")}
            </button>
        }
    };
    let nothing = ViewFn::from(move || {
        if no_project.get() {
            return view! {
                <Empty title=tr!("siteSkills.common.noProjects") says=tr!("siteSkills.personas.noProjectsHint") />
            }
            .into_any();
        }
        if looked_for.read().trim().is_empty()
            && status.read().is_empty()
            && project.read().is_empty()
        {
            return view! {
                <Empty title=tr!("siteSkills.personas.emptyTitle") says=tr!("siteSkills.personas.emptyHint")
                    action=ViewFnOnce::from(new) />
            }
            .into_any();
        }
        view! {
            <Empty title=tr!("siteSkills.personas.noMatching") says=tr!("siteSkills.personas.noMatchingHint")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=everything_again>{tr!("siteSkills.common.clear")}</button>
                }) />
        }
        .into_any()
    });
    let ticked = Selection::default();
    // What one looks at changed: what was ticked before is not in sight.
    Effect::new(move |_| {
        for filter in [looked_for, status, project] {
            filter.track();
        }
        ticked.clear();
    });
    let removes = RwSignal::new(Vec::<Uuid>::new());
    let row = move |persona: PersonaSeen| view! { <PersonaRow persona=persona personas=personas ticked=ticked /> };
    view! {
        <Page title=Concept::Personas.name() says=tr!("siteSkills.personas.description") count=count
            action=ViewFnOnce::from(move || view! { <Show when=move || !no_project.get()>{new()}</Show> })
            under=ViewFnOnce::from(|| view! {
                <Explained key="personas" what=tr!("nomenclature.personas.what") why=tr!("nomenclature.personas.why")
                    different=tr!("nomenclature.personas.different") />
                <HowItWorks says=tr!("siteSkills.personas.explainer") />
            })>
            <FilterBar words=typed hint=tr!("siteSkills.personas.searchPlaceholder") on=on on_clear=clear>
                <OfProject value=project />
                <Select label=tr!("siteSkills.common.allStatuses") choices=statuses.get_value() value=status />
            </FilterBar>
            <Listing list=personas ticked=ticked label=Concept::Personas.name() nothing=nothing row=row
                how_many=|shown, total| match shown < total {
                    true => tr!("plans.loaded", loaded = shown, total = total),
                    false => trn!("front.personas.count.one", "front.personas.count.other", total),
                }
                on_delete=Callback::new(move |ids| removes.set(ids)) />
        </Page>
        <Show when=move || !removes.read().is_empty()>
            <RemoveAll ids=removes at=at
                title=|n| trn!("front.personas.bulkTitle.one", "front.personas.bulkTitle.other", n)
                says=|_| tr!("front.personas.bulkBody")
                gone=|n| trn!("front.personas.deletedMany.one", "front.personas.deletedMany.other", n)
                on_done=Callback::new(move |()| { ticked.clear(); personas.again(); }) />
        </Show>
        <Show when=move || writes.get()>
            <Write project=project.get_untracked() open=writes />
        </Show>
    }
}

/// `…/dir/file.rs`: enough to know it by.
fn short(path: &str) -> String {
    let parts: Vec<&str> = path.split('/').collect();
    match parts.len() {
        ..3 => path.to_string(),
        n => format!("…/{}", parts[n - 2..].join("/")),
    }
}

/// How much it knows, and what it knows best.
fn knowing(it: Knows) -> impl IntoView {
    let left = it.files.saturating_sub(it.first_files.len());
    let paths = it.first_files.join("\n");
    let first: Vec<String> = it.first_files.iter().map(|path| short(path)).collect();
    let more = (left > 0).then(|| format!("  +{left}"));
    view! {
        <Fact drawing=lu::LuFileCode says=trn!("siteSkills.nouns.file.one", "siteSkills.nouns.file.other", it.files) />
        {(it.skills > 0).then(|| view! {
            <Fact drawing=lu::LuBrain says=trn!("siteSkills.nouns.skill.one", "siteSkills.nouns.skill.other", it.skills) />
        })}
        {(!first.is_empty()).then(|| view! { <code class="po-paths" title=paths>{first.join("  ")}{more}</code> })}
    }
}

#[component]
fn PersonaRow(
    persona: PersonaSeen,
    personas: Paged<PersonaSeen>,
    ticked: Selection,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = persona.heading.id;
    let choose = Callback::new(move |status: PersonaStatus| {
        stands(notices, id, status, move || personas.again());
        personas.amend(id, |it| it.status = status);
    });
    let name = persona.heading.name;
    let actions = vec![goes(notices, id, name.clone(), move || personas.again())];
    let used = usize::try_from(persona.activation_count).unwrap_or_default();
    let measured = |name: String, (tone, level): (Tone, String), share: f64| {
        let title = format!("{name} {}", percent(share));
        view! {
            <span class="po-fact" title=title>{name}" "<span class=format!("po-level-word {}", tone.class())>{level}</span></span>
        }
    };
    let (alive, holds) = (persona.energy, persona.cohesion);
    let (status, owner) = (persona.status, persona.heading.project_id);
    // Never used, it neither succeeds nor fails.
    let succeeds = (used > 0).then(|| {
        let share = format!("{:.0}", persona.success_rate * 100.0);
        tr!("siteSkills.personas.success", value = share)
    });
    let facts = move || {
        view! {
            <StatusChoice status=Signal::stored(status) on_choice=choose />
            {match owner {
                Some(_) => view! { <InProject id=owner /> }.into_any(),
                None => view! { <Fact says=tr!("siteSkills.common.global") /> }.into_any(),
            }}
            {measured(tr!("siteSkills.common.energy"), energy(alive), alive)}
            {measured(tr!("siteSkills.common.cohesion"), cohesion(holds), holds)}
            {succeeds.map(|says| view! { <Fact drawing=lu::LuCircleCheck says=says /> })}
            {(used > 0).then(|| view! {
                <Fact drawing=lu::LuZap says=trn!("siteSkills.nouns.activation.one", "siteSkills.nouns.activation.other", used) />
            })}
            {persona.knows.map(knowing)}
        }
    };
    let last = persona.last_activated.map(|at| at.timestamp_millis());
    let trailing = move || match last {
        Some(ms) => view! { <RelativeTime ms=ms /> }.into_any(),
        None => {
            view! { <span class="po-when">{tr!("siteSkills.common.neverUsed")}</span> }.into_any()
        }
    };
    let (menu_of, tick_of) = (name.clone(), name.clone());
    view! {
        <Row title=name href=here.one(Concept::Personas, id) says=persona.heading.description.unwrap_or_default()
            tone=Signal::stored(status.tone()) over=Signal::stored(status == PersonaStatus::Archived)
            leading=ViewFnOnce::from(move || view! {
                <Tick id=id of=tick_of selection=ticked shown=Callback::new(move |()| personas.ids()) />
            })
            trailing=ViewFnOnce::from(trailing)
            facts=ViewFnOnce::from(facts)
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_is_known_by_its_end() {
        assert_eq!(short("src/api/routes.rs"), "…/api/routes.rs");
        assert_eq!(short("/home/somebody/src/main.rs"), "…/src/main.rs");
        assert_eq!(short("src/main.rs"), "src/main.rs");
    }
}
