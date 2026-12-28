use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::decisions::DecisionNode;
use po_contract::events::EntityType;
use po_contract::notes::{NoteSeen, NoteStatus};
use po_contract::skills::{
    CalledBy, SkillAdvice, SkillAnswer, SkillHealth, SkillMembers, SkillQuestion, SkillSeen,
    SkillStatus, TriggerSeen, TriggerType, UNRELIABLE,
};
use uuid::Uuid;

use super::decisions;
use super::notes::{self, Kind, Tags};
use super::one::{One, Without, named_here};
use super::parts::filled;
use super::projects::page_of;
use super::relations::unlink;
use super::skills::{Rewrite, Template, at, cohesion, ends, energy, rate, stands};
use crate::api;
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{self, Concept};
use crate::reading::{Answer, Reading, reading};
use crate::shell::Here;
use crate::ui::{
    Action, Each, Empty, Fact, Facts, Field, Form, Gauge, Gauges, ListGroup, Prose, RelativeTime,
    Row, RowMenu, Rows, RowsToCome, Section, StatusChoice, Tone, TryAgain, copied, icon, percent,
    saved, shown, use_notices, words,
};
use crate::{tr, trn};

/// One skill: what it knows, what makes it come up, and how it does.
#[component]
pub fn Skill() -> impl IntoView {
    let address = named_here();
    super::skills::with_projects(move |projects| {
        let live = live::using();
        let id = Uuid::parse_str(&address.read()).ok();
        let skill = reading(move || {
            live.follow(EntityType::Skill);
            let projects = projects.clone();
            async move {
                let id = id.ok_or_else(super::catalog::unavailable)?;
                let it: SkillSeen = api::get(&at(id)).await?;
                if it.heading.id != id
                    || it
                        .heading
                        .project_id
                        .is_some_and(|p| !projects.contains(&p))
                {
                    return Err(super::catalog::unavailable());
                }
                Ok(it)
            }
        });
        let without = Without {
            not_there: tr!("siteSkills.skillDetail.notFound"),
            back: tr!("siteSkills.skillDetail.parent.allSkills"),
            failed: tr!("siteSkills.skillDetail.loadFailed"),
        };
        let title = |it: &SkillSeen| it.heading.name.clone();
        let page = move |id, it| view! { <Whole id=id it=it skill=skill /> };
        view! { <One of=skill among=Concept::Skills title=title without=without page=page /> }
    })
}

/// What is open above the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Doing {
    Rewriting,
    Templating,
    Trying,
}

#[component]
fn Whole(id: Uuid, it: Memo<Option<SkillSeen>>, skill: Reading<SkillSeen>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let name = Signal::derive(move || {
        let it = it.read();
        it.as_ref()
            .map(|it| it.heading.name.clone())
            .unwrap_or_default()
    });
    let status = Signal::derive(move || {
        it.read()
            .as_ref()
            .map_or(SkillStatus::Active, |it| it.status)
    });
    let on_status = Callback::new(move |status: SkillStatus| {
        stands(notices, id, status, move || skill.again());
        skill.amend(move |it| it.status = status);
    });
    let doing = RwSignal::new(None::<Doing>);
    let go = StoredValue::new_local(use_navigate());
    let to_the_list = move || {
        let list = nav::explore_skills(&here.slug.get_untracked());
        go.try_with_value(|go| go(nav::within(&list), Default::default()));
    };
    let export = move || {
        let name = name.read_untracked().to_lowercase();
        let name = name.split_whitespace().collect::<Vec<_>>().join("-");
        let done = tr!("siteSkills.skillDetail.exported");
        saved(
            notices,
            format!("{}/export", at(id)),
            format!("skill-{name}.json"),
            Some(done),
        );
    };
    let copy = move || copied(notices, id.to_string(), tr!("siteKnowledge.note.copied"));
    let actions = move || {
        let it = it.get()?;
        let mut all = vec![
            Action::new(tr!("siteSkills.common.edit"), lu::LuPencil, move || {
                doing.set(Some(Doing::Rewriting))
            }),
            Action::new(
                tr!("siteSkills.skillDetail.exportPackage"),
                lu::LuDownload,
                export,
            ),
            Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuCopy, copy),
        ];
        all.extend(ends(notices, &it, move || skill.again(), to_the_list));
        Some(view! { <RowMenu of=name actions=all /> })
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
            <Fact drawing=lu::LuZap says=trn!("siteSkills.nouns.activation.one", "siteSkills.nouns.activation.other", used) />
            {match it.last_activated {
                Some(at) => view! {
                    <RelativeTime ms=at.timestamp_millis() before=format!("{} ", tr!("siteSkills.skillDetail.used")) />
                }.into_any(),
                None => view! { <Fact says=tr!("siteSkills.common.neverUsed") /> }.into_any(),
            }}
            <Fact says=format!("v{}", it.version) />
            {it.tags.into_iter().map(|tag| view! { <bdi class="po-tag">"#"{tag}</bdi> }).collect_view()}
        })
    };
    let says = move || {
        let it = it.read();
        let says = it.as_ref()?.heading.description.clone();
        says.filter(|it| !it.is_empty())
            .map(|says| view! { <p class="po-thing-says"><bdi>{says}</bdi></p> })
    };
    let list = move || nav::explore_skills(&here.slug.read());
    let done = Callback::new(move |()| skill.again());
    view! {
        <article class="po-page">
            <header class="po-thing">
                <a class="po-parent" href=list>{icon(Concept::Skills.icon())}{Concept::Skills.name()}</a>
                <div>
                    <h1><bdi>{name}</bdi></h1>
                    <div class="po-thing-does">
                        <button type="button" class="vw-bouton vw-bouton--petit" on:click=move |_| doing.set(Some(Doing::Trying))>
                            {icon(lu::LuZap)}{tr!("siteSkills.skillDetail.testActivation")}
                        </button>
                        {actions}
                    </div>
                </div>
                {says}
                <div class="po-row-facts"><StatusChoice status=status on_choice=on_status />{owner}{facts}</div>
            </header>
            <p class="po-hint">{tr!("siteSkills.skillDetail.explainer")}</p>
            <Section title=tr!("siteSkills.skillDetail.sections.vitalSigns") says=tr!("siteSkills.skillDetail.vitals.hint")>
                {move || it.get().map(|it| view! { <Gauges all=vitals(&it) /> })}
            </Section>
            <Health id=id it=it />
            <Members id=id it=it />
            <Triggers it=it />
            <Section title=tr!("siteSkills.skillDetail.template.title") says=tr!("siteSkills.skillDetail.template.hint")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit" on:click=move |_| doing.set(Some(Doing::Templating))>
                        {icon(lu::LuPencil)}{tr!("siteSkills.common.edit")}
                    </button>
                })>
                <Told it=it />
            </Section>
            <Section title=tr!("siteSkills.skillDetail.sections.details")>
                {move || it.get().map(|it| view! { <Facts items=details(it) /> })}
            </Section>
        </article>
        {move || doing.get().and_then(|what| {
            let it = it.get_untracked()?;
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { doing.set(None) });
            Some(match what {
                Doing::Rewriting => view! { <Rewrite skill=it open=open on_done=done /> }.into_any(),
                Doing::Templating => view! { <Template skill=it open=open on_done=done /> }.into_any(),
                Doing::Trying => view! { <Try id=id open=open /> }.into_any(),
            })
        })}
    }
}

/// What is measured of it, and what each measure means.
fn vitals(it: &SkillSeen) -> Vec<Gauge> {
    let said = |says: String| says.into_any();
    let share = |name: String, share: f64, (tone, word): (Tone, String), means: String| Gauge {
        name,
        says: format!("{word} · {}", percent(share)).into_any(),
        level: Some((share, tone)),
        means,
    };
    // Never used, it is neither good nor bad.
    let hits = match it.activation_count {
        0 => Gauge {
            name: tr!("siteSkills.skillDetail.vitals.hitRate"),
            says: said("–".to_string()),
            level: None,
            means: tr!("siteRest.metrics.skillHint.hitRate"),
        },
        _ => share(
            tr!("siteSkills.skillDetail.vitals.hitRate"),
            it.hit_rate,
            rate(it.hit_rate),
            tr!("siteRest.metrics.skillHint.hitRate"),
        ),
    };
    let count = |name: String, n: i64, means: String| Gauge {
        name,
        says: n.into_any(),
        level: None,
        means,
    };
    vec![
        share(
            tr!("siteSkills.skillDetail.vitals.energy"),
            it.energy,
            energy(it.energy),
            tr!("siteRest.metrics.skillHint.energy"),
        ),
        share(
            tr!("siteSkills.skillDetail.vitals.cohesion"),
            it.cohesion,
            cohesion(it.cohesion),
            tr!("siteRest.metrics.skillHint.cohesion"),
        ),
        hits,
        count(
            tr!("siteSkills.skillDetail.vitals.activations"),
            it.activation_count,
            tr!("siteRest.metrics.skillHint.activations"),
        ),
        count(
            tr!("siteSkills.skillDetail.vitals.coverage"),
            it.coverage,
            tr!("siteRest.metrics.skillHint.coverage"),
        ),
    ]
}

/// Whether to keep it, to watch it, or to put it away.
#[component]
fn Health(id: Uuid, it: Memo<Option<SkillSeen>>) -> impl IntoView {
    // It is counted from what the skill is: read again when that changes.
    let changed = Memo::new(move |_| it.read().as_ref().and_then(|it| it.heading.updated_at));
    let health = reading(move || {
        changed.track();
        async move { api::get::<SkillHealth>(&format!("{}/health", at(id))).await }
    });
    let days = |n: i64| {
        let n = usize::try_from(n).unwrap_or_default();
        trn!("siteSkills.nouns.day.one", "siteSkills.nouns.day.other", n)
    };
    let body = move || match health.get() {
        Answer::Waiting => view! { <RowsToCome rows=1 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| health.again());
            view! { <TryAgain title=tr!("siteSkills.skillDetail.health.unavailable") why=why again=again /> }.into_any()
        }
        Answer::Ready(it) => {
            let (tone, word) = match it.recommendation {
                SkillAdvice::Healthy => (
                    Tone::Success,
                    tr!("siteSkills.skillDetail.recommendation.healthy"),
                ),
                SkillAdvice::NeedsAttention => (
                    Tone::Warning,
                    tr!("siteSkills.skillDetail.recommendation.needsAttention"),
                ),
                SkillAdvice::AtRisk => (
                    Tone::Danger,
                    tr!("siteSkills.skillDetail.recommendation.atRisk"),
                ),
                SkillAdvice::ShouldArchive => (
                    Tone::Muted,
                    tr!("siteSkills.skillDetail.recommendation.shouldArchive"),
                ),
            };
            let validated = match it.is_validated {
                true => tr!("siteSkills.skillDetail.details.validated"),
                false => tr!("siteSkills.skillDetail.health.notValidated"),
            };
            let probation = it.in_probation.then(|| {
                let left = it.probation_days_remaining;
                let left = left.map(|n| tr!("siteSkills.skillDetail.health.probationRemaining", days = days(n)));
                let (begins, ends) = (
                    tr!("siteSkills.skillDetail.health.inProbation"),
                    tr!("siteSkills.skillDetail.health.probationExplain"),
                );
                view! { <p class="po-notice po-tone--warning">{icon(lu::LuShieldAlert)}<span>{begins}{left}{ends}</span></p> }
            });
            view! {
                <div class="po-card">
                    <div class="po-row-facts">
                        <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{word}</span>
                        <Fact says=validated />
                        {it.days_since_import.map(|n| view! {
                            <Fact says=tr!("siteSkills.skillDetail.health.importedAgo", days = days(n)) />
                        })}
                    </div>
                    {(!it.explanation.is_empty()).then(|| view! { <p><bdi>{it.explanation}</bdi></p> })}
                    {probation}
                </div>
            }
            .into_any()
        }
    };
    view! {
        <Section title=tr!("siteSkills.skillDetail.sections.health") says=tr!("siteSkills.skillDetail.health.hint")>{body}</Section>
    }
}

// ============================================================================
// What it knows
// ============================================================================

/// Some rows of a long list, then the others when one asks for them.
#[component]
fn Several<T, V>(
    #[prop(into)] title: String,
    of: Signal<Vec<T>>,
    row: impl Fn(T) -> V + Copy + Send + Sync + 'static,
) -> impl IntoView
where
    T: serde::Serialize + Clone + Send + Sync + 'static,
    V: IntoView + 'static,
{
    const AT_ONCE: usize = 20;
    let most = RwSignal::new(AT_ONCE);
    let count = Signal::derive(move || of.read().len());
    let seen = Signal::derive(move || {
        let of = of.read();
        of.iter().take(most.get()).cloned().collect::<Vec<_>>()
    });
    view! {
        <Show when=move || count.get() != 0>
            <ListGroup title=title.clone() count=count><Each of=seen row=row /></ListGroup>
            <Show when=move || count.get().gt(&most.get())>
                <button type="button" class="vw-bouton po-more" on:click=move |_| most.update(|n| *n += AT_ONCE)>
                    {tr!("ui.loadMore.more")}
                </button>
            </Show>
        </Show>
    }
}

#[component]
fn Members(id: Uuid, it: Memo<Option<SkillSeen>>) -> impl IntoView {
    let here = Here::using();
    let live = live::using();
    let members = reading(move || {
        live.follow(EntityType::Skill);
        async move { api::get::<SkillMembers>(&format!("{}/members", at(id))).await }
    });
    let again = Callback::new(move |()| members.again());
    let name = move || {
        let it = it.read_untracked();
        let name = it.as_ref().map(|it| it.heading.name.clone());
        name.unwrap_or_else(|| tr!("siteSkills.skillDetail.members.thisSkill"))
    };
    let leaves = move |kind: &str, member: Uuid, title: String, says: String| {
        let at = format!("{}/members/{kind}/{member}", at(id));
        let mut leaves = unlink(
            at,
            tr!("siteSkills.skillDetail.members.memberRemoved"),
            again,
        );
        leaves.label = tr!("siteSkills.common.remove");
        leaves.once_sure(title, says)
    };
    let note = move |note: NoteSeen| {
        let leaves = leaves(
            "note",
            note.id,
            tr!("siteSkills.skillDetail.members.removeNoteTitle"),
            tr!(
                "siteSkills.skillDetail.members.removeNoteDescription",
                name = name()
            ),
        );
        view! { <NoteRow note=note trailing=None actions=vec![leaves] /> }
    };
    let decision = move |it: DecisionNode| {
        let leaves = leaves(
            "decision",
            it.id,
            tr!("siteSkills.skillDetail.members.removeDecisionTitle"),
            tr!(
                "siteSkills.skillDetail.members.removeDecisionDescription",
                name = name()
            ),
        );
        let (title, ms) = (decisions::title_of(&it), it.decided_at.timestamp_millis());
        let menu_of = title.clone();
        let chosen = it.chosen_option.clone().filter(|it| !it.is_empty());
        view! {
            <Row title=title href=here.one(Concept::Decisions, it.id)
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
                facts=ViewFnOnce::from(move || view! {
                    {shown(&it.status)}
                    {chosen.map(|chosen| view! {
                        <Fact drawing=lu::LuCircleCheck says=tr!("siteSkills.skillDetail.members.chosen", option = chosen) />
                    })}
                })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![leaves] /> }) />
        }
    };
    let known = Memo::new(move |_| members.ready());
    let all_notes = Signal::derive(move || known.get().map(|it| it.notes).unwrap_or_default());
    let all_decisions =
        Signal::derive(move || known.get().map(|it| it.decisions).unwrap_or_default());
    let count = Signal::derive(move || {
        let known = known.read();
        known.as_ref().map(|it| it.notes.len() + it.decisions.len())
    });
    let state = Memo::new(move |_| {
        let is_empty = |it: &SkillMembers| it.notes.is_empty() && it.decisions.is_empty();
        members
            .state
            .with(|answer| crate::reading::Shape::of(answer, is_empty))
    });
    let body = move || {
        use crate::reading::Shape;
        match state.get() {
            Shape::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
            Shape::Failed(why) => view! {
                <TryAgain title=tr!("siteSkills.skillDetail.members.unavailable") why=why again=again />
            }
            .into_any(),
            Shape::Nothing => view! {
                <Empty title=tr!("siteSkills.skillDetail.members.none") says=tr!("siteSkills.skillDetail.members.noneHint") />
            }
            .into_any(),
            Shape::Something => view! {
                <Several title=Concept::Notes.name() of=all_notes row=note />
                <Several title=tr!("siteSkills.skillDetail.members.decisions") of=all_decisions row=decision />
            }
            .into_any(),
        }
    };
    view! {
        <Section title=tr!("siteSkills.skillDetail.sections.members") says=tr!("siteSkills.skillDetail.members.hint") count=count>
            {body}
        </Section>
    }
}

/// A note, as it is said here: what it says, and where it stands when that is worth telling.
#[component]
fn NoteRow(note: NoteSeen, trailing: Option<String>, actions: Vec<Action>) -> impl IntoView {
    let here = Here::using();
    let title = notes::title_of(&note);
    let (menu_of, ms) = (title.clone(), note.created_at.timestamp_millis());
    let page = notes::page_of(&note);
    view! {
        <Row title=title href=here.one(page, note.id) says=words::preview(&note.content)
            trailing=ViewFnOnce::from(move || match trailing {
                Some(says) => view! { <span class="po-low">{says}</span> }.into_any(),
                None => view! { <RelativeTime ms=ms /> }.into_any(),
            })
            facts=ViewFnOnce::from(move || view! {
                {(note.status != NoteStatus::Active).then(|| shown(&note.status))}
                {shown(&note.importance)}
                <Kind of=note.note_type />
                <Tags tags=note.tags />
            })
            menu=ViewFnOnce::from(move || (!actions.is_empty()).then(|| view! { <RowMenu of=menu_of actions=actions /> })) />
    }
}

// ============================================================================
// What makes it come up
// ============================================================================

#[component]
fn Triggers(it: Memo<Option<SkillSeen>>) -> impl IntoView {
    let triggers = Memo::new(move |_| {
        let it = it.read();
        it.as_ref().map(|it| it.trigger_patterns.clone())
    });
    let row = |it: TriggerSeen| {
        let (kind, means) = match it.pattern_type {
            TriggerType::Regex => (
                tr!("siteRest.metrics.triggerType.regex.label"),
                tr!("siteRest.metrics.triggerType.regex.hint"),
            ),
            TriggerType::FileGlob => (
                tr!("siteRest.metrics.triggerType.fileGlob.label"),
                tr!("siteRest.metrics.triggerType.fileGlob.hint"),
            ),
            TriggerType::Semantic => (
                tr!("siteRest.metrics.triggerType.semantic.label"),
                tr!("siteRest.metrics.triggerType.semantic.hint"),
            ),
            TriggerType::McpAction => (
                tr!("siteRest.metrics.triggerType.mcpAction.label"),
                tr!("siteRest.metrics.triggerType.mcpAction.hint"),
            ),
        };
        // A vector is not read: what it is says enough.
        let title = match it.pattern_type {
            TriggerType::Semantic => kind.clone(),
            _ => it.pattern_value,
        };
        let quality = it.quality_score.map(|score| {
            let mut says = tr!(
                "siteSkills.skillDetail.triggers.quality",
                value = format!("{score:.2}")
            );
            let passed_over = score < UNRELIABLE;
            if passed_over {
                says.push_str(" · ");
                says.push_str(&tr!("siteSkills.skillDetail.triggers.unreliable"));
            }
            let tone = if passed_over {
                Tone::Warning
            } else {
                Tone::Neutral
            };
            view! { <span class=format!("po-fact {}", tone.class())>{says}</span> }
        });
        let sure = format!("{:.2}", it.confidence_threshold);
        view! {
            <Row title=title says=means facts=ViewFnOnce::from(move || view! {
                <Fact says=kind />
                <Fact says=tr!("siteSkills.skillDetail.triggers.threshold", value = sure) />
                {quality}
            }) />
        }
    };
    let body = move || {
        match triggers.get() {
        None => ().into_any(),
        Some(all) if all.is_empty() => view! {
            <Empty title=tr!("siteSkills.skillDetail.triggers.none") says=tr!("siteSkills.skillDetail.triggers.noneHint") />
        }
        .into_any(),
        Some(all) => view! {
            <Rows label=tr!("siteSkills.skillDetail.triggers.listLabel")>{all.into_iter().map(row).collect_view()}</Rows>
        }
        .into_any(),
    }
    };
    view! {
        <Section title=tr!("siteSkills.skillDetail.sections.triggers") says=tr!("siteSkills.skillDetail.triggers.hint")
            count=Signal::derive(move || triggers.read().as_ref().map(Vec::len))>
            {body}
        </Section>
    }
}

/// What it says besides its notes.
#[component]
fn Told(it: Memo<Option<SkillSeen>>) -> impl IntoView {
    let says = Memo::new(move |_| {
        let it = it.read();
        let says = it.as_ref().and_then(|it| it.context_template.clone());
        says.unwrap_or_default()
    });
    view! {
        <Show when=move || !says.read().trim().is_empty() fallback=|| view! {
            <Empty title=tr!("siteSkills.skillDetail.template.none") says=tr!("siteSkills.skillDetail.template.noneHint") />
        }>
            <div class="po-card po-said"><Prose text=says /></div>
        </Show>
    }
}

fn details(it: SkillSeen) -> Vec<(String, AnyView)> {
    let when =
        |at: chrono::DateTime<chrono::Utc>| in_full(&Moment::at(at.timestamp_millis())).into_any();
    let mut all = vec![(
        tr!("siteSkills.skillDetail.details.created"),
        when(it.heading.created_at),
    )];
    if let Some(at) = it.heading.updated_at {
        all.push((tr!("siteSkills.skillDetail.details.updated"), when(at)));
    }
    let used = it.last_activated.map(when);
    let used = used.unwrap_or_else(|| tr!("siteSkills.common.never").into_any());
    all.push((tr!("siteSkills.skillDetail.details.lastUsed"), used));
    if let Some(at) = it.imported_at {
        all.push((tr!("siteSkills.skillDetail.details.imported"), when(at)));
        let validated = match it.is_validated {
            true => tr!("siteSkills.common.yes"),
            false => tr!("siteSkills.common.no"),
        };
        all.push((
            tr!("siteSkills.skillDetail.details.validated"),
            validated.into_any(),
        ));
    }
    if let Some(print) = it.fingerprint {
        let short: String = print.chars().take(16).collect();
        let short = view! { <code title=print>{short}"…"</code> };
        all.push((
            tr!("siteSkills.skillDetail.details.fingerprint"),
            short.into_any(),
        ));
    }
    let id = view! { <code>{it.heading.id.to_string()}</code> };
    all.push((tr!("siteSkills.skillDetail.details.id"), id.into_any()));
    all
}

// ============================================================================
// Asked as an agent would
// ============================================================================

#[component]
fn Try(id: Uuid, open: RwSignal<bool>) -> impl IntoView {
    let question = RwSignal::new(String::new());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let answer = RwSignal::new(None::<SkillAnswer>);
    let ask = move || {
        let Some(query) = filled(question) else {
            return wrong.set(Some(tr!("forms.error.required")));
        };
        busy.set(true);
        leptos::task::spawn_local(async move {
            let at = format!("{}/activate", at(id));
            match api::write::<SkillAnswer>(Method::POST, &at, &SkillQuestion { query }).await {
                Ok(it) => drop(answer.try_set(Some(it))),
                Err(why) => drop(wrong.try_set(Some(why.said()))),
            }
            busy.try_set(false);
        });
    };
    view! {
        <Form title=tr!("siteSkills.skillDetail.testActivation") save=tr!("siteSkills.common.activate") open=open busy=busy on_save=ask>
            <p class="po-sheet-text">{tr!("siteSkills.skillDetail.activation.hint")}</p>
            <Field label=tr!("siteSkills.skillDetail.activation.queryAria") hint=tr!("siteSkills.skillDetail.activation.queryPlaceholder")
                value=question error=wrong autofocus=true />
            <div aria-live="polite">{move || answer.get().map(answered)}</div>
        </Form>
    }
}

/// What it would tell: how sure it is, the notes that it would use and why, then the text itself.
fn answered(it: SkillAnswer) -> impl IntoView {
    let (tone, _) = rate(it.confidence);
    let filled = format!("width:{}", percent(it.confidence));
    let notes = trn!(
        "siteSkills.nouns.note.one",
        "siteSkills.nouns.note.other",
        it.activated_notes.len()
    );
    let decisions = trn!(
        "siteSkills.nouns.decision.one",
        "siteSkills.nouns.decision.other",
        it.relevant_decisions.len()
    );
    let row = |called: po_contract::skills::NoteCalled| {
        let why = match called.source {
            CalledBy::Direct => tr!("siteSkills.skillDetail.activation.directMember"),
            CalledBy::Propagated { via, hops } => {
                let hops = trn!(
                    "siteSkills.nouns.hop.one",
                    "siteSkills.nouns.hop.other",
                    hops
                );
                let via = via.to_string().chars().take(8).collect::<String>();
                tr!(
                    "siteSkills.skillDetail.activation.propagated",
                    via = via,
                    hops = hops
                )
            }
        };
        let says = format!("{why} · {}", percent(called.activation_score));
        view! { <NoteRow note=called.note trailing=Some(says) actions=Vec::new() /> }
    };
    let rows: Vec<_> = it.activated_notes.into_iter().map(row).collect();
    let text = Signal::stored(it.context_text);
    view! {
        <div class="po-answered">
            <p>{tr!("siteSkills.skillDetail.activation.confidence")}<span>{percent(it.confidence)}</span></p>
            <span class=format!("po-level {}", tone.class()) aria-hidden="true"><span style=filled></span></span>
            <div class="po-row-facts">
                <Fact says=tr!("siteSkills.skillDetail.activation.activated", notes = notes) />
                <Fact says=decisions />
            </div>
            {(!rows.is_empty()).then(|| view! { <Rows label=tr!("siteSkills.skillDetail.activation.activatedNotesAria")>{rows}</Rows> })}
            {(!text.read().trim().is_empty()).then(|| view! { <div class="po-card po-said"><Prose text=text /></div> })}
        </div>
    }
}
