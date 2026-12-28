use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::events::EntityType;
use po_contract::notes::NoteType;
use po_contract::personas::{PersonaOrigin, PersonaSeen, PersonaStatus, Tie, Ties};
use po_contract::skills::SkillStatus;
use serde_json::json;
use uuid::Uuid;

use super::notes::Kind;
use super::one::{One, Without, named_here};
use super::parts::takes_away_with;
use super::personas::{Rewrite, at, goes, stands};
use super::projects::page_of;
use super::relations::Several;
use super::skills::{cohesion, energy, rate};
use crate::api;
use crate::chat::lasts;
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{self, Concept};
use crate::reading::{Reading, Shape, reading};
use crate::shell::Here;
use crate::ui::{
    Action, Empty, Fact, Facts, Gauge, Gauges, HowItWorks, Prose, RelativeTime, Row, RowMenu,
    RowsToCome, Section, StatusChoice, Tone, TryAgain, copied, icon, percent, shown, use_notices,
    words,
};
use crate::{tr, trn};

/// One persona: how it does, how it works, and what it knows.
#[component]
pub fn Persona() -> impl IntoView {
    let (live, id) = (live::using(), named_here());
    let persona = reading(move || {
        live.follow(EntityType::Persona);
        let id = id.get();
        async move { api::get::<PersonaSeen>(&format!("/api/personas/{}", api::encoded(&id))).await }
    });
    let without = Without {
        not_there: tr!("siteSkills.personaDetail.notFound"),
        back: tr!("siteSkills.personaDetail.allPersonas"),
        failed: tr!("siteSkills.personaDetail.notFoundHint"),
    };
    let title = |it: &PersonaSeen| it.heading.name.clone();
    let page = move |id, it| view! { <Whole id=id it=it persona=persona /> };
    view! { <One of=persona among=Concept::Personas title=title without=without page=page /> }
}

fn born(of: PersonaOrigin) -> String {
    match of {
        PersonaOrigin::Manual => tr!("siteSkills.personaDetail.origin.manual"),
        PersonaOrigin::AutoBuild => tr!("siteSkills.personaDetail.origin.autoBuild"),
        PersonaOrigin::Imported => tr!("siteSkills.personaDetail.origin.imported"),
    }
}

#[component]
fn Whole(id: Uuid, it: Memo<Option<PersonaSeen>>, persona: Reading<PersonaSeen>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let live = live::using();
    let ties = reading(move || {
        live.follow(EntityType::Persona);
        async move { api::get::<Ties>(&format!("{}/subgraph", at(id))).await }
    });
    let name = Signal::derive(move || {
        let it = it.read();
        it.as_ref()
            .map(|it| it.heading.name.clone())
            .unwrap_or_default()
    });
    let status = Signal::derive(move || {
        let it = it.read();
        it.as_ref().map_or(PersonaStatus::Active, |it| it.status)
    });
    let on_status = Callback::new(move |status: PersonaStatus| {
        stands(notices, id, status, move || persona.again());
        persona.amend(move |it| it.status = status);
    });
    let (rewrites, wakes) = (RwSignal::new(false), RwSignal::new(false));
    let go = StoredValue::new_local(use_navigate());
    let to_the_list = move || {
        let list = Concept::Personas.at(&here.slug.get_untracked());
        go.try_with_value(|go| go(nav::within(&list), Default::default()));
    };
    let wake = move |_| {
        wakes.set(true);
        leptos::task::spawn_local(async move {
            let at = format!("{}/activate", at(id));
            match api::change(Method::POST, &at, Some(&json!({}))).await {
                Ok(()) => notices.done(tr!("siteSkills.personaDetail.activated")),
                Err(why) => notices.failed(why.said()),
            }
            persona.again();
            wakes.try_set(false);
        });
    };
    let copy = move || copied(notices, id.to_string(), tr!("siteKnowledge.note.copied"));
    let actions = move || {
        let name_now = name.get();
        let edit = move || rewrites.set(true);
        let all = vec![
            Action::new(tr!("siteSkills.common.edit"), lu::LuPencil, edit),
            Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuCopy, copy),
            goes(notices, id, name_now, to_the_list),
        ];
        view! { <RowMenu of=name actions=all /> }
    };
    let owner = move || {
        let it = it.read();
        let owner = it.as_ref()?.heading.project_id;
        let Some(owner) = owner else {
            return Some(view! { <Fact says=tr!("siteSkills.common.global") /> }.into_any());
        };
        let known = here.projects.ready()?;
        let project = known.into_iter().find(|it| it.id == owner)?;
        let page = page_of(&here.slug.read(), &project.slug);
        Some(view! { <a class="po-fact" href=page>{icon(Concept::Projects.icon())}<bdi>{project.name}</bdi></a> }.into_any())
    };
    let facts = move || {
        let it = it.get()?;
        let used = usize::try_from(it.activation_count).unwrap_or_default();
        Some(view! {
            <Fact says=born(it.origin) />
            <Fact drawing=lu::LuZap says=trn!("siteSkills.nouns.activation.one", "siteSkills.nouns.activation.other", used) />
            {match it.last_activated {
                Some(at) => view! {
                    <RelativeTime ms=at.timestamp_millis() before=format!("{} ", tr!("siteSkills.personaDetail.used")) />
                }.into_any(),
                None => view! { <Fact says=tr!("siteSkills.common.neverUsed") /> }.into_any(),
            }}
        })
    };
    let says = move || {
        let it = it.read();
        let says = it.as_ref()?.heading.description.clone();
        let says = says.filter(|it| !it.is_empty())?;
        Some(view! { <p class="po-thing-says"><bdi>{says}</bdi></p> })
    };
    let linked = Memo::new(move |_| ties.ready().map(|ties| how_many(&ties)));
    let list = move || Concept::Personas.at(&here.slug.read());
    let done = Callback::new(move |()| persona.again());
    view! {
        <article class="po-page">
            <header class="po-thing">
                <a class="po-parent" href=list>{icon(Concept::Personas.icon())}{Concept::Personas.name()}</a>
                <div>
                    <h1><bdi>{name}</bdi></h1>
                    <div class="po-thing-does">
                        <button type="button" class="vw-bouton vw-bouton--petit" disabled=wakes on:click=wake>
                            {icon(lu::LuZap)}{tr!("siteSkills.common.activate")}
                        </button>
                        {actions}
                    </div>
                </div>
                {says}
                <div class="po-row-facts"><StatusChoice status=status on_choice=on_status />{owner}{facts}</div>
            </header>
            <HowItWorks says=tr!("siteSkills.personaDetail.explainer") />
            <Section title=tr!("siteSkills.personaDetail.vitalSigns") says=tr!("siteSkills.personaDetail.vitalSignsHint")>
                {move || it.get().map(|it| view! { <Gauges all=vitals(&it, linked.get()) /> })}
            </Section>
            <Section title=tr!("siteSkills.personaDetail.executionSettings") says=tr!("siteSkills.personaDetail.executionSettingsHint")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit" on:click=move |_| rewrites.set(true)>
                        {icon(lu::LuPencil)}{tr!("siteSkills.common.edit")}
                    </button>
                })>
                {move || it.get().map(|it| view! { <Facts items=works(&it) /> })}
                <Told it=it />
            </Section>
            <Knows id=id ties=ties />
            <Section title=tr!("siteSkills.personaDetail.details")>
                {move || it.get().map(|it| view! { <Facts items=details(&it) /> })}
            </Section>
        </article>
        {move || rewrites.get().then(|| {
            let it = it.get_untracked()?;
            Some(view! { <Rewrite persona=it open=rewrites on_done=done /> })
        })}
    }
}

/// What is measured of it, and what each measure means. The server gives a coverage and a freshness as well: nothing
/// measures them, they are always 0.
fn vitals(it: &PersonaSeen, linked: Option<usize>) -> Vec<Gauge> {
    let share = |name: String, share: f64, (tone, word): (Tone, String), means: String| Gauge {
        name,
        says: format!("{word} · {}", percent(share)).into_any(),
        level: Some((share, tone)),
        means,
    };
    let plain = |name: String, says: Option<String>, means: String| Gauge {
        name,
        says: says.unwrap_or_else(|| "–".into()).into_any(),
        level: None,
        means,
    };
    let was_used = it.activation_count > 0;
    let success = tr!("siteSkills.personaDetail.metrics.successRate");
    let means = tr!("siteRest.metrics.personaHint.successRate");
    let mut all = vec![
        share(
            tr!("siteSkills.common.energy"),
            it.energy,
            energy(it.energy),
            tr!("siteRest.metrics.personaHint.energy"),
        ),
        share(
            tr!("siteSkills.common.cohesion"),
            it.cohesion,
            cohesion(it.cohesion),
            tr!("siteRest.metrics.personaHint.cohesion"),
        ),
        // Never used, it is neither good nor bad.
        match was_used {
            true => share(success, it.success_rate, rate(it.success_rate), means),
            false => plain(success, None, means),
        },
        plain(
            tr!("siteSkills.personaDetail.metrics.activations"),
            Some(it.activation_count.to_string()),
            tr!("siteRest.metrics.personaHint.activations"),
        ),
        plain(
            tr!("siteSkills.personaDetail.metrics.avgDuration"),
            Some(it.avg_duration_secs)
                .filter(|secs| *secs > 0.0)
                .map(|secs| lasts((secs * 1000.0) as i64)),
            tr!("siteRest.metrics.personaHint.avgDuration"),
        ),
    ];
    if let Some(linked) = linked {
        all.push(plain(
            tr!("siteSkills.personaDetail.metrics.linkedEntities"),
            Some(linked.to_string()),
            tr!("siteRest.metrics.personaHint.entities"),
        ));
    }
    all
}

/// How an agent works with it.
fn works(it: &PersonaSeen) -> Vec<(String, AnyView)> {
    let or = |said: Option<String>, usual: String| said.unwrap_or(usual).into_any();
    let complexity = it.complexity_default.as_deref().map(|it| match it {
        "simple" => tr!("forms.persona.complexitySimple"),
        "complex" => tr!("forms.persona.complexityComplex"),
        "creative" => tr!("forms.persona.complexityCreative"),
        other => other.to_string(),
    });
    let timeout = it
        .timeout_secs
        .map(|secs| lasts(i64::try_from(secs).unwrap_or(i64::MAX).saturating_mul(1000)));
    vec![
        (
            tr!("siteSkills.personaDetail.settings.model"),
            or(
                it.model_preference.clone(),
                tr!("siteSkills.personaDetail.settings.modelDefault"),
            ),
        ),
        (
            tr!("siteSkills.personaDetail.settings.complexity"),
            or(
                complexity,
                tr!("siteSkills.personaDetail.settings.complexityAutomatic"),
            ),
        ),
        (
            tr!("siteSkills.personaDetail.settings.timeout"),
            or(
                timeout,
                tr!("siteSkills.personaDetail.settings.timeoutDefault"),
            ),
        ),
        (
            tr!("siteSkills.personaDetail.settings.maxCost"),
            or(
                it.max_cost_usd.map(|usd| format!("${usd:.2}")),
                tr!("siteSkills.personaDetail.settings.noLimit"),
            ),
        ),
    ]
}

/// What an agent is told when it is this one.
#[component]
fn Told(it: Memo<Option<PersonaSeen>>) -> impl IntoView {
    let says = Memo::new(move |_| {
        let it = it.read();
        let says = it.as_ref().and_then(|it| it.system_prompt_override.clone());
        says.unwrap_or_default()
    });
    view! {
        <Show when=move || !says.read().trim().is_empty()>
            <p class="po-hint">{tr!("siteSkills.personaDetail.systemPrompt")}</p>
            <div class="po-card po-said"><Prose text=says /></div>
        </Show>
    }
}

fn how_many(ties: &Ties) -> usize {
    let Ties {
        files,
        functions,
        notes,
        decisions,
        skills,
        protocols,
        parents,
        children,
    } = ties;
    let known = [files, functions, notes, decisions, skills, protocols];
    let kin = [parents, children];
    known.iter().chain(&kin).map(|all| all.len()).sum()
}

/// What sort of thing a persona is linked to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sort {
    File,
    Function,
    Note,
    Decision,
    Skill,
    Protocol,
    Parent,
    Child,
}

impl Sort {
    const ALL: [Self; 8] = [
        Self::File,
        Self::Function,
        Self::Note,
        Self::Decision,
        Self::Skill,
        Self::Protocol,
        Self::Parent,
        Self::Child,
    ];

    fn of(self, ties: Ties) -> Vec<Tie> {
        match self {
            Self::File => ties.files,
            Self::Function => ties.functions,
            Self::Note => ties.notes,
            Self::Decision => ties.decisions,
            Self::Skill => ties.skills,
            Self::Protocol => ties.protocols,
            Self::Parent => ties.parents,
            Self::Child => ties.children,
        }
    }

    fn title(self) -> String {
        match self {
            Self::File => tr!("siteSkills.personaDetail.relations.files"),
            Self::Function => tr!("siteSkills.personaDetail.relations.functions"),
            Self::Note => tr!("siteSkills.personaDetail.relations.notes"),
            Self::Decision => tr!("siteSkills.personaDetail.relations.decisions"),
            Self::Skill => tr!("siteSkills.personaDetail.relations.skills"),
            Self::Protocol => tr!("siteSkills.personaDetail.relations.protocols"),
            Self::Parent => tr!("siteSkills.personaDetail.relations.parents"),
            Self::Child => tr!("siteSkills.personaDetail.relations.children"),
        }
    }

    /// Its page.
    fn page(self) -> Option<Concept> {
        match self {
            // A symbol of the code has none.
            Self::File | Self::Function => None,
            Self::Note => Some(Concept::Notes),
            Self::Decision => Some(Concept::Decisions),
            Self::Skill => Some(Concept::Skills),
            Self::Protocol => Some(Concept::Protocols),
            Self::Parent | Self::Child => Some(Concept::Personas),
        }
    }

    /// Where a link of this sort is taken away, and what is told with it: a path or a name of code does not fit in an
    /// address. None: it is taken away from the other end.
    fn unlinked(self, persona: Uuid, id: &str) -> Option<(String, Option<serde_json::Value>)> {
        let at = |what: &str| format!("{}/{what}", at(persona));
        let one = |what: &str| Some((at(&format!("{what}/{id}")), None));
        match self {
            Self::File => Some((at("files"), Some(json!({ "file_path": id })))),
            Self::Function => Some((at("functions"), Some(json!({ "function_name": id })))),
            Self::Note => one("notes"),
            Self::Decision => one("decisions"),
            Self::Skill => one("skills"),
            Self::Protocol => one("protocols"),
            Self::Parent => one("extends"),
            Self::Child => None,
        }
    }
}

#[component]
fn Knows(id: Uuid, ties: Reading<Ties>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let again = Callback::new(move |()| ties.again());
    let known = Memo::new(move |_| ties.ready());
    let shape = Memo::new(move |_| {
        let is_empty = |ties: &Ties| how_many(ties) == 0;
        ties.state.with(|answer| Shape::of(answer, is_empty))
    });
    let count = Signal::derive(move || known.read().as_ref().map(how_many));
    let row = move |sort: Sort, tie: Tie| {
        let is_code = sort.page().is_none();
        let title = tie.name.as_deref().and_then(words::title);
        let title = title.unwrap_or_else(|| tie.entity_id.clone());
        let to: Option<Uuid> = tie.entity_id.parse().ok();
        let href = sort.page().zip(to).map(|(page, to)| here.one(page, to));
        let weight = format!("{:.2}", tie.weight);
        let weighs = tr!("siteSkills.personaDetail.linkWeight", weight = weight);
        let share = percent(tie.weight);
        let detail = tie.detail;
        let facts = move || match sort {
            Sort::Note => detail
                .and_then(|it| it.parse::<NoteType>().ok())
                .map(|it| view! { <Kind of=it /> }.into_any()),
            Sort::Skill => detail
                .and_then(|it| it.parse::<SkillStatus>().ok())
                .map(|it| shown(&it).into_any()),
            Sort::Decision => detail.map(|it| {
                let says = tr!("siteSkills.skillDetail.members.chosen", option = it);
                view! { <Fact drawing=lu::LuCircleCheck says=says /> }.into_any()
            }),
            _ => None,
        };
        let menu_of = title.clone();
        let unlink = sort.unlinked(id, &tie.entity_id).map(|(at, with)| {
            let run = move || {
                let done = tr!("siteSkills.personaDetail.linkRemoved");
                takes_away_with(notices, at.clone(), with.clone(), done, again)
            };
            Action::new(tr!("siteSkills.personaDetail.unlink"), lu::LuUnlink, run).once_sure(
                tr!("siteSkills.personaDetail.unlinkTitle"),
                tr!("siteSkills.personaDetail.unlinkDescription"),
            )
        });
        view! {
            <Row title=title href=MaybeProp::derive(move || href.map(|href| href.get()))
                leading=ViewFnOnce::from(move || is_code.then(|| icon(if sort == Sort::File { lu::LuFileCode } else { lu::LuSquareFunction })))
                trailing=ViewFnOnce::from(move || view! { <span class="po-low" title=weighs>{share}</span> })
                facts=ViewFnOnce::from(facts)
                menu=ViewFnOnce::from(move || unlink.map(|unlink| view! { <RowMenu of=menu_of actions=vec![unlink] /> })) />
        }
    };
    let group = move |sort: Sort| {
        let of = Signal::derive(move || known.get().map(|ties| sort.of(ties)).unwrap_or_default());
        view! { <Several title=sort.title() of=of row=move |tie| row(sort, tie) /> }
    };
    let body = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
        Shape::Failed(why) => view! {
            <TryAgain title=tr!("siteSkills.personaDetail.relationsUnavailable") why=why again=again />
        }
        .into_any(),
        Shape::Nothing => view! {
            <Empty title=tr!("siteSkills.personaDetail.nothingLinked") says=tr!("siteSkills.personaDetail.nothingLinkedHint") />
        }
        .into_any(),
        Shape::Something => Sort::ALL.map(group).collect_view().into_any(),
    }
    };
    view! {
        <Section title=tr!("siteSkills.personaDetail.knows") says=tr!("siteSkills.personaDetail.knowsHint") count=count>{body}</Section>
    }
}

fn details(it: &PersonaSeen) -> Vec<(String, AnyView)> {
    let when =
        |at: chrono::DateTime<chrono::Utc>| in_full(&Moment::at(at.timestamp_millis())).into_any();
    let mut all = Vec::new();
    if it.heading.project_id.is_none() {
        let says = tr!("siteSkills.personaDetail.facts.projectGlobal");
        all.push((tr!("siteSkills.common.project"), says.into_any()));
    }
    all.push((
        tr!("siteSkills.personaDetail.facts.origin"),
        born(it.origin).into_any(),
    ));
    all.push((
        tr!("siteSkills.personaDetail.facts.created"),
        when(it.heading.created_at),
    ));
    if let Some(at) = it.heading.updated_at {
        all.push((tr!("siteSkills.personaDetail.facts.updated"), when(at)));
    }
    let used = it.last_activated.map(when);
    let used = used.unwrap_or_else(|| tr!("siteSkills.common.never").into_any());
    all.push((tr!("siteSkills.personaDetail.facts.lastUsed"), used));
    let id = view! { <code>{it.heading.id.to_string()}</code> };
    all.push((tr!("siteSkills.personaDetail.facts.id"), id.into_any()));
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_link_is_taken_away_where_the_server_takes_it() {
        let id = Uuid::from_u128(7);
        let to = |sort: Sort| sort.unlinked(id, "x");
        let (at, with) = to(Sort::File).unwrap();
        assert!(at.ends_with("/files") && with.unwrap()["file_path"] == "x");
        let (at, with) = to(Sort::Function).unwrap();
        assert!(at.ends_with("/functions") && with.unwrap()["function_name"] == "x");
        let (at, with) = to(Sort::Parent).unwrap();
        assert!(at.ends_with("/extends/x") && with.is_none());
        assert!(to(Sort::Child).is_none());
    }

    #[test]
    fn all_that_it_is_linked_to_is_counted_and_shown() {
        let tie = |id: &str| Tie {
            entity_id: id.into(),
            weight: 1.0,
            name: None,
            detail: None,
        };
        let one = |id: &str| vec![tie(id)];
        let ties = Ties {
            files: one("0"),
            functions: one("1"),
            notes: one("2"),
            decisions: one("3"),
            skills: one("4"),
            protocols: one("5"),
            parents: one("6"),
            children: one("7"),
        };
        assert_eq!(how_many(&ties), 8);
        let shown = Sort::ALL.map(|sort| sort.of(ties.clone())[0].entity_id.clone());
        assert_eq!(shown, ["0", "1", "2", "3", "4", "5", "6", "7"]);
    }
}
