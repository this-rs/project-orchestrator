use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::{use_navigate, use_params_map};
use po_contract::events::EntityType;
use po_contract::notes::{
    AssertedSeen, AssertionSeen, MemoryHorizon, NoteAnchorSeen, NoteAround, NoteChangeSeen,
    NoteChanged, NoteImportance, NoteScope, NoteSeen, NoteStatus, NotesAround,
};
use serde::Serialize;
use uuid::Uuid;

use super::conversations::Conversations;
use super::notes::{Invalidate, Kind, Rewrite, Write, at, change, confirm, place_of, title_of};
use crate::api::{self, encoded, with_query};
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{self, Concept};
use crate::reading::{Answer, Reading, reading};
use crate::shell::Here;
use crate::ui::things::{LINKED_TO, drawing_of, kind_of, short};
use crate::ui::{
    Action, Choice, Confirm, Empty, Fact, Facts, Field, Form, Gauge, Gauges, Page, Prose,
    RelativeTime, Row, RowMenu, Rows, RowsToCome, Section, Select, Status, StatusChoice, Tone,
    TryAgain, icon, percent, shown, use_notices, words,
};
use crate::{tr, trn};

/// One note: what it says, what it is about, and how alive it is.
#[component]
pub fn Note() -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let params = use_params_map();
    let id = Memo::new(move |_| params.read().get("id").unwrap_or_default());
    let note = reading(move || {
        live.follow(EntityType::Note);
        let at = format!("/api/notes/{}", encoded(&id.read()));
        async move { api::get::<NoteSeen>(&at).await }
    });
    Effect::new(move |_| here.thing.set(note.ready().map(|it| title_of(&it))));
    on_cleanup(move || here.thing.set(None));

    // The page stays while the note is read again: what one is typing is kept.
    let known = Memo::new(move |_| match note.get() {
        Answer::Waiting => Known::Waiting,
        Answer::Ready(it) => Known::There(it.id),
        Answer::Failed(why) => Known::No(why),
    });
    let list = move || Concept::Notes.at(&here.slug.read());
    move || {
        match known.get() {
        Known::Waiting => view! { <div class="po-page"><RowsToCome rows=3 /></div> }.into_any(),
        Known::No(why) if why.is_not_there() => view! {
            <Page title=tr!("siteKnowledge.note.notFound")>
                <Empty title=tr!("siteKnowledge.shared.notFoundHint") action=ViewFnOnce::from(move || view! {
                    <a class="vw-bouton" href=list>{tr!("siteKnowledge.note.backToNotes")}</a>
                }) />
            </Page>
        }
        .into_any(),
        Known::No(why) => {
            let again = Callback::new(move |()| note.again());
            view! { <TryAgain title=tr!("siteKnowledge.note.loadFailedTitle") why=why again=again /> }.into_any()
        }
        Known::There(id) => view! { <Whole id=id note=note /> }.into_any(),
    }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Known {
    Waiting,
    There(Uuid),
    No(api::Failure),
}

/// What is open above the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Doing {
    Rewriting,
    Linking,
    Replacing,
    Invalidating,
}

#[component]
fn Whole(id: Uuid, note: Reading<NoteSeen>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let last = StoredValue::new(None::<NoteSeen>);
    // What is known of it. It is there: this part of the page is only drawn with it.
    let it = Memo::new(move |_| {
        if let Some(now) = note.ready() {
            last.set_value(Some(now));
        }
        last.get_value()
    });
    let title = Signal::derive(move || it.read().as_ref().map(title_of).unwrap_or_default());
    Effect::new(move |_| crate::ui::named(title.get()));

    let status = Signal::derive(move || {
        it.read()
            .as_ref()
            .map_or(NoteStatus::Active, |it| it.status)
    });
    let importance = Signal::derive(move || {
        it.read()
            .as_ref()
            .map_or(NoteImportance::Medium, |it| it.importance)
    });
    let on_status = Callback::new(move |status: NoteStatus| {
        let changed = NoteChanged {
            status: Some(status),
            ..Default::default()
        };
        let done = tr!("siteKnowledge.note.statusChanged", status = status.word());
        change(notices, id, changed, done, move || note.again());
        note.amend(move |it| it.status = status);
    });
    let on_importance = Callback::new(move |importance: NoteImportance| {
        let changed = NoteChanged {
            importance: Some(importance),
            ..Default::default()
        };
        let done = tr!(
            "siteKnowledge.note.importanceSet",
            importance = importance.word()
        );
        change(notices, id, changed, done, move || note.again());
        note.amend(move |it| it.importance = importance);
    });
    let doing = RwSignal::new(None::<Doing>);
    let go = StoredValue::new_local(use_navigate());
    let goes = move |to: String| {
        go.try_with_value(|go| {
            go(
                to.strip_prefix(nav::BASE).unwrap_or(&to),
                Default::default(),
            )
        });
    };
    let delete = move || {
        let list = Concept::Notes.at(&here.slug.get_untracked());
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("siteKnowledge.note.deleted"));
                    goes(list);
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let copy = move || {
        leptos::task::spawn_local(async move {
            let written = window().navigator().clipboard().write_text(&id.to_string());
            match wasm_bindgen_futures::JsFuture::from(written).await {
                Ok(_) => notices.done(tr!("siteKnowledge.note.copied")),
                Err(_) => notices.failed(tr!("siteKnowledge.note.copyFailed")),
            }
        });
    };
    let is_replaced = Memo::new(move |_| {
        it.read()
            .as_ref()
            .is_some_and(|it| it.superseded_by.is_some())
    });
    let actions = move || {
        let opens =
            |label, drawing, what| Action::new(label, drawing, move || doing.set(Some(what)));
        let mut delete = Action::new(tr!("siteKnowledge.shared.delete"), lu::LuTrash2, delete);
        delete.confirm = Some(Confirm {
            title: tr!("siteKnowledge.note.deleteTitle"),
            what_happens: tr!("siteKnowledge.note.deleteDescription"),
        });
        let mut all = vec![
            opens(
                tr!("siteKnowledge.shared.edit"),
                lu::LuPencil,
                Doing::Rewriting,
            ),
            opens(
                tr!("siteKnowledge.note.linkTitle"),
                lu::LuLink2,
                Doing::Linking,
            ),
        ];
        if !is_replaced.get() {
            all.push(opens(
                tr!("siteKnowledge.note.supersedeAction"),
                lu::LuReplace,
                Doing::Replacing,
            ));
        }
        if status.get() != NoteStatus::Obsolete {
            all.push(opens(
                tr!("siteKnowledge.note.invalidateAction"),
                lu::LuCircleX,
                Doing::Invalidating,
            ));
        }
        all.extend([
            Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuCopy, copy),
            delete,
        ]);
        all
    };
    // It asks to be read again: what one does first is to say that it still holds.
    let waits = move || {
        let is_old = it
            .read()
            .as_ref()
            .is_some_and(|it| it.staleness_score >= 0.5);
        is_old || matches!(status.get(), NoteStatus::NeedsReview | NoteStatus::Stale)
    };
    let still_holds = move |_| {
        confirm(notices, id, move || {
            note.amend(|it| (it.status, it.staleness_score) = (NoteStatus::Active, 0.0));
            note.again();
        });
    };
    let facts = move || {
        let it = it.get()?;
        let (tags, confirmed) = (it.tags, it.last_confirmed_at);
        Some(view! {
            <Kind of=it.note_type />
            {scope_of(&it.scope).map(|says| view! { <Fact title=says.clone() says=says /> })}
            <RelativeTime ms=it.created_at.timestamp_millis() before=format!("{} ", tr!("siteKnowledge.note.created")) />
            {confirmed.map(|at| view! {
                <RelativeTime ms=at.timestamp_millis() before=format!("{} ", tr!("siteKnowledge.note.confirmedPrefix")) />
            })}
            {tags.into_iter().map(|tag| view! { <bdi class="po-tag">"#"{tag}</bdi> }).collect_view()}
        })
    };
    let body = Signal::derive(move || {
        it.read()
            .as_ref()
            .map(|it| words::body(&it.content).to_string())
            .unwrap_or_default()
    });
    let other = move |id: Uuid| Concept::Notes.one_at(&here.slug.read(), &id.to_string());
    let versions = move || {
        let it = it.read();
        let it = it.as_ref()?;
        Some(view! {
            {it.superseded_by.map(|id| view! {
                <p class="po-notice po-tone--warning">{icon(lu::LuArrowRightLeft)}<span>
                    {tr!("siteKnowledge.note.newerVersion")}" "<a href=other(id)>{tr!("siteKnowledge.note.openNewer")}</a>
                </span></p>
            })}
            {it.supersedes.map(|id| view! {
                <p class="po-notice po-tone--neutral">{icon(lu::LuArrowRightLeft)}<span>
                    {tr!("siteKnowledge.note.replacesOlder")}" "<a href=other(id)>{tr!("siteKnowledge.note.seePrevious")}</a>
                </span></p>
            })}
        })
    };
    let list = move || Concept::Notes.at(&here.slug.read());
    let done = Callback::new(move |()| note.again());

    view! {
        <article class="po-page">
            <header class="po-thing">
                <a class="po-parent" href=list>{icon(Concept::Notes.icon())}{Concept::Notes.name()}</a>
                <div>
                    <h1><bdi>{title}</bdi></h1>
                    <div class="po-thing-does">
                        <button type="button" class="vw-bouton vw-bouton--petit" class=("vw-bouton--primaire", waits) on:click=still_holds>
                            {icon(lu::LuCheck)}{tr!("siteKnowledge.note.confirmButton")}
                        </button>
                        {move || view! { <RowMenu of=title actions=actions() /> }}
                    </div>
                </div>
                <div class="po-row-facts">
                    <StatusChoice status=status on_choice=on_status />
                    <StatusChoice status=importance on_choice=on_importance />
                    {facts}
                </div>
            </header>
            {versions}
            <Show when=move || !body.read().is_empty()>
                <section class="po-card po-said" aria-label=tr!("siteKnowledge.note.contentAria")><Prose text=body /></section>
            </Show>

            <About id=id note=note it=it on_link=Callback::new(move |()| doing.set(Some(Doing::Linking))) />
            <Section title=tr!("siteKnowledge.note.health") says=tr!("siteKnowledge.note.healthDescription")>
                {move || it.get().map(|it| view! { <Gauges all=health(it) /> })}
            </Section>
            <Around id=id it=it />
            <History it=it />
            <Conversations of="note" id=id />
            <Section title=tr!("siteKnowledge.note.details")>
                {move || it.get().map(|it| view! { <Facts items=details(it) /> })}
            </Section>
        </article>
        {move || doing.get().and_then(|what| {
            let it = it.get_untracked()?;
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { doing.set(None) });
            Some(match what {
                Doing::Rewriting => view! { <Rewrite note=it open=open on_done=done /> }.into_any(),
                Doing::Linking => view! { <Link id=id open=open on_done=done /> }.into_any(),
                Doing::Replacing => view! {
                    <Write open=open title=tr!("siteKnowledge.note.supersedeTitle") save=tr!("siteKnowledge.note.supersedeSubmit") after=it
                        on_written=Callback::new(move |new: NoteSeen| {
                            notices.done(tr!("siteKnowledge.note.newVersion"));
                            goes(Concept::Notes.one_at(&here.slug.get_untracked(), &new.id.to_string()));
                        }) />
                }
                .into_any(),
                Doing::Invalidating => view! {
                    <Invalidate id=id on_close=Callback::new(move |()| doing.set(None)) on_done=done />
                }
                .into_any(),
            })
        })}
    }
}

fn scope_of(scope: &NoteScope) -> Option<String> {
    match (scope, place_of(scope)) {
        (NoteScope::Workspace, _) => Some(tr!("front.scope.workspace")),
        (_, None) => Some(tr!("front.scope.project")),
        (_, Some(at)) => Some(at.to_string()),
    }
}

// ============================================================================
// What it is about
// ============================================================================

#[component]
fn About(
    id: Uuid,
    note: Reading<NoteSeen>,
    it: Memo<Option<NoteSeen>>,
    on_link: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let anchors = Memo::new(move |_| {
        it.read()
            .as_ref()
            .map(|it| it.anchors.clone())
            .unwrap_or_default()
    });
    let link = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit" on:click=move |_| on_link.run(())>
                {icon(lu::LuLink2)}{tr!("siteKnowledge.note.link")}
            </button>
        }
    };
    let row = move |anchor: NoteAnchorSeen| {
        let NoteAnchorSeen {
            entity_type: kind,
            entity_id: thing,
            last_verified,
            is_valid,
        } = anchor;
        let name = short(&kind, &thing);
        let href = here.leads_to(&kind, &thing);
        let unlink = {
            let at = format!("{}/links/{}/{}", at(id), encoded(&kind), encoded(&thing));
            move || {
                let at = at.clone();
                leptos::task::spawn_local(async move {
                    match api::change(Method::DELETE, &at, None::<&()>).await {
                        Ok(()) => {
                            note.again();
                            notices.done(tr!("siteKnowledge.note.linkRemoved"));
                        }
                        Err(why) => notices.failed(why.said()),
                    }
                });
            }
        };
        let unlink = Action::new(tr!("siteKnowledge.note.unlink"), lu::LuUnlink, unlink).once_sure(
            tr!("siteKnowledge.note.unlinkTitle"),
            tr!("siteKnowledge.note.unlinkDescription", name = name),
        );
        let (drawing, word) = (drawing_of(&kind), kind_of(&kind));
        let whole = if name == thing { String::new() } else { thing };
        let menu_of = name.clone();
        view! {
            <Row title=name href=href says=whole
                leading=ViewFnOnce::from(move || icon(drawing))
                trailing=ViewFnOnce::from(move || last_verified.map(|at| view! {
                    <RelativeTime ms=at.timestamp_millis() before=format!("{} ", tr!("siteKnowledge.note.verified")) />
                }))
                facts=ViewFnOnce::from(move || view! {
                    {(!is_valid).then(|| view! {
                        <span class=format!("po-status {}", Tone::Danger.class())>
                            {icon(lu::LuUnlink)}{tr!("siteKnowledge.note.brokenAnchor")}
                        </span>
                    })}
                    <Fact says=word />
                })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![unlink] /> }) />
        }
    };
    view! {
        <Section title=tr!("siteKnowledge.note.linkedTo") says=tr!("siteKnowledge.note.linkedDescription")
            count=Signal::derive(move || Some(anchors.read().len())) action=ViewFnOnce::from(link)>
            {move || {
                let anchors = anchors.get();
                if anchors.is_empty() {
                    return view! {
                        <Empty title=tr!("siteKnowledge.note.notLinked") says=tr!("siteKnowledge.note.notLinkedDescription") />
                    }.into_any();
                }
                view! { <Rows label=tr!("siteKnowledge.note.linkedAria")>{anchors.into_iter().map(row).collect_view()}</Rows> }.into_any()
            }}
        </Section>
    }
}

/// What a note is linked to, as it is asked for.
#[derive(Serialize)]
struct Linked {
    entity_type: String,
    entity_id: String,
}

#[component]
fn Link(id: Uuid, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let (kind, thing) = (
        RwSignal::new("file".to_string()),
        RwSignal::new(String::new()),
    );
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let kinds: Vec<_> = LINKED_TO.map(|it| Choice::new(it, kind_of(it))).into();
    let save = move || {
        let entity_id = thing.read_untracked().trim().to_string();
        if entity_id.is_empty() {
            return wrong.set(Some(tr!("forms.error.required")));
        }
        busy.set(true);
        let linked = Linked {
            entity_type: kind.get_untracked(),
            entity_id,
        };
        leptos::task::spawn_local(async move {
            match api::change(Method::POST, &format!("{}/links", at(id)), Some(&linked)).await {
                Ok(()) => {
                    on_done.try_run(());
                    notices.done(tr!("siteKnowledge.note.linked"));
                    open.try_set(false);
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    view! {
        <Form title=tr!("siteKnowledge.note.linkTitle") save=tr!("siteKnowledge.note.link") open=open busy=busy on_save=save>
            <Select label=tr!("forms.field.entityType") choices=kinds value=kind titled=true />
            <Field label=tr!("forms.field.entity") hint="src/api/handlers.rs" value=thing error=wrong autofocus=true />
        </Form>
    }
}

// ============================================================================
// How alive it is
// ============================================================================

fn times(n: i64) -> String {
    let n = usize::try_from(n).unwrap_or_default();
    trn!(
        "siteKnowledge.shared.times.one",
        "siteKnowledge.shared.times.other",
        n
    )
}

fn said(says: String) -> AnyView {
    says.into_any()
}

/// What the memory of the project goes by to show it, or not. What says nothing is left out.
fn health(note: NoteSeen) -> Vec<Gauge> {
    let from = |share: f64, good: f64, fair: f64| match share {
        share if share >= good => Tone::Success,
        share if share >= fair => Tone::Warning,
        _ => Tone::Muted,
    };
    let energy = match note.energy {
        0.7.. => tr!("siteRest.note.energy.alive"),
        0.3.. => tr!("siteRest.note.energy.fading"),
        _ => tr!("siteRest.note.energy.dormant"),
    };
    let (stale, how_stale) = match note.staleness_score {
        0.6.. => (Tone::Danger, tr!("siteRest.note.staleness.stale")),
        0.3.. => (Tone::Warning, tr!("siteRest.note.staleness.ageing")),
        _ => (Tone::Success, tr!("siteRest.note.staleness.fresh")),
    };
    let mut all = vec![
        Gauge {
            name: tr!("siteKnowledge.note.energy"),
            says: said(percent(note.energy)),
            level: Some((note.energy, from(note.energy, 0.7, 0.3))),
            means: tr!("siteKnowledge.note.energyExplain", text = energy),
        },
        Gauge {
            name: tr!("siteKnowledge.note.staleness"),
            says: said(percent(note.staleness_score)),
            level: Some((note.staleness_score, stale)),
            means: tr!("siteKnowledge.note.stalenessExplain", text = how_stale),
        },
        used(&note),
        memory(&note.memory_horizon),
    ];
    if !note.anchors.is_empty() {
        let (total, valid) = (
            note.anchors.len(),
            note.anchors.iter().filter(|it| it.is_valid).count(),
        );
        let share = valid as f64 / total as f64;
        all.push(Gauge {
            name: tr!("siteKnowledge.note.anchors"),
            says: said(tr!(
                "siteKnowledge.note.anchorsValue",
                valid = valid,
                total = total
            )),
            level: Some((share, from(share, 1.0, 0.0))),
            means: tr!("siteKnowledge.note.anchorsExplain"),
        });
    }
    if let Some(at) = note.freshness_pinged_at {
        all.push(Gauge {
            name: tr!("siteKnowledge.note.codeActivity"),
            says: view! { <RelativeTime ms=at.timestamp_millis() /> }.into_any(),
            level: None,
            means: tr!("siteKnowledge.note.codeActivityExplain"),
        });
    }
    if note.scar_intensity > 0.0 {
        let lower = (note.scar_intensity * 70.0).round();
        all.push(Gauge {
            name: tr!("siteKnowledge.note.scar"),
            says: said(percent(note.scar_intensity)),
            level: Some((note.scar_intensity, Tone::Danger)),
            means: tr!("siteKnowledge.note.scarExplain", percent = lower),
        });
    }
    let checked = note
        .assertion_rule
        .map(|rule| checked(rule, note.last_assertion_result));
    all.extend(checked);
    all
}

fn used(note: &NoteSeen) -> Gauge {
    let (count, last) = (times(note.activation_count), note.last_activated);
    Gauge {
        name: tr!("siteKnowledge.note.usedBy"),
        says: view! {
            {count}
            {last.map(|at| view! {
                " · "<RelativeTime ms=at.timestamp_millis() before=format!("{} ", tr!("siteKnowledge.note.last")) />
            })}
        }
        .into_any(),
        level: None,
        means: match note.reactivation_count {
            ..=0 => tr!("siteKnowledge.note.usedByExplain"),
            n => tr!("siteKnowledge.note.usedByReused", times = times(n)),
        },
    }
}

fn memory(horizon: &MemoryHorizon) -> Gauge {
    let (says, means) = match horizon {
        MemoryHorizon::Ephemeral => (
            tr!("siteRest.note.horizon.ephemeral.label"),
            tr!("siteRest.note.horizon.ephemeral.explain"),
        ),
        MemoryHorizon::Operational => (
            tr!("siteRest.note.horizon.operational.label"),
            tr!("siteRest.note.horizon.operational.explain"),
        ),
        MemoryHorizon::Consolidated => (
            tr!("siteRest.note.horizon.consolidated.label"),
            tr!("siteRest.note.horizon.consolidated.explain"),
        ),
    };
    Gauge {
        name: tr!("siteKnowledge.note.memory"),
        says: said(says),
        level: None,
        means,
    }
}

fn checked(rule: AssertionSeen, last: Option<AssertedSeen>) -> Gauge {
    let check = rule.check_type.replace('_', " ");
    let mut means = tr!(
        "siteKnowledge.note.assertionExplain",
        check = check,
        target = rule.target
    );
    let says = match last {
        None => said(tr!("siteKnowledge.note.notChecked")),
        Some(last) => {
            means = format!("{means} {}", last.message);
            let (tone, word) = match last.passed {
                true => (Tone::Success, tr!("front.passed")),
                false => (Tone::Danger, tr!("ui.status.failed")),
            };
            view! { <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{word}</span> }.into_any()
        }
    };
    Gauge {
        name: tr!("siteKnowledge.note.assertion"),
        says,
        level: None,
        means,
    }
}

// ============================================================================
// What else is known there
// ============================================================================

/// The other notes that come to one of the things that it is about.
#[component]
fn Around(id: Uuid, it: Memo<Option<NoteSeen>>) -> impl IntoView {
    const SHOWN: usize = 20;
    let (here, live) = (Here::using(), live::using());
    // A thing is chosen by its place in the list: a file can have any name.
    let things = Memo::new(move |_| {
        let anchors = it
            .read()
            .as_ref()
            .map(|it| it.anchors.clone())
            .unwrap_or_default();
        anchors
            .into_iter()
            .map(|it| (it.entity_type, it.entity_id))
            .collect::<Vec<_>>()
    });
    let chosen = RwSignal::new("0".to_string());
    let thing = Memo::new(move |_| {
        let at = chosen.read().parse::<usize>().unwrap_or_default();
        let things = things.read();
        things.get(at).or(things.first()).cloned()
    });
    let around = reading(move || {
        live.follow(EntityType::Note);
        let at = thing.get().map(|(kind, thing)| {
            let query = [
                ("entity_type", Some(&*kind)),
                ("entity_id", Some(&*thing)),
                ("max_depth", Some("2")),
            ];
            with_query("/api/notes/context", &query)
        });
        async move {
            let Some(at) = at else { return Ok(Vec::new()) };
            let NotesAround {
                direct_notes,
                propagated_notes,
            } = api::get(&at).await?;
            let direct = direct_notes.into_iter().map(|note| NoteAround {
                note,
                relevance_score: 1.0,
                source_entity: String::new(),
                distance: 0,
            });
            let mut all: Vec<NoteAround> = Vec::new();
            for one in direct.chain(propagated_notes) {
                if one.note.id != id && !all.iter().any(|it| it.note.id == one.note.id) {
                    all.push(one);
                }
            }
            all.sort_by(|a, b| {
                a.distance
                    .cmp(&b.distance)
                    .then(b.relevance_score.total_cmp(&a.relevance_score))
            });
            Ok(all)
        }
    });
    let choices = Signal::derive(move || {
        let things = things.get().into_iter().enumerate();
        things
            .map(|(n, (kind, id))| {
                Choice::new(
                    n.to_string(),
                    format!("{} · {}", kind_of(&kind), short(&kind, &id)),
                )
            })
            .collect::<Vec<_>>()
    });
    let row = move |one: NoteAround| {
        let NoteAround {
            note,
            relevance_score,
            source_entity,
            distance,
        } = one;
        let how = if distance == 0 {
            tr!("siteKnowledge.note.direct")
        } else {
            percent(relevance_score)
        };
        let far = match distance {
            0 => tr!("siteKnowledge.note.attachedHere"),
            n => trn!(
                "siteKnowledge.note.hops.one",
                "siteKnowledge.note.hops.other",
                n
            ),
        };
        let via =
            (distance > 0 && !source_entity.is_empty()).then(|| short("file", &source_entity));
        view! {
            <Row title=title_of(&note) href=here.one(Concept::Notes, note.id)
                trailing=ViewFnOnce::from(move || view! { <span class="po-when">{how}</span> })
                facts=ViewFnOnce::from(move || view! {
                    {shown(&note.status)}
                    <Kind of=note.note_type />
                    {via.map(|via| view! { <Fact title=source_entity says=tr!("siteKnowledge.note.via", source = via) /> })}
                    <Fact says=far />
                }) />
        }
    };
    let choose = move || {
        (choices.read().len() > 1).then(|| view! { <Select label=tr!("siteKnowledge.note.linkedAria") choices=choices value=chosen /> })
    };
    let says = move || {
        let thing = thing.get();
        thing
            .map(|(kind, id)| {
                tr!(
                    "siteKnowledge.note.relatedDescription",
                    name = short(&kind, &id)
                )
            })
            .unwrap_or_default()
    };
    view! {
        <Show when=move || thing.read().is_some()>
            {move || view! {
                <Section title=tr!("siteKnowledge.note.related") says=says()
                    count=Signal::derive(move || around.ready().map(|all| all.len())) action=ViewFnOnce::from(move || choose)>
                    {move || match around.get() {
                        Answer::Waiting => view! { <RowsToCome rows=3 /> }.into_any(),
                        Answer::Failed(why) => {
                            let again = Callback::new(move |()| around.again());
                            view! { <TryAgain title=tr!("siteKnowledge.note.relatedFailed") why=why again=again /> }.into_any()
                        }
                        Answer::Ready(all) if all.is_empty() => view! {
                            <Empty title=tr!("siteKnowledge.note.relatedNone") says=tr!("siteKnowledge.note.relatedNoneDescription") />
                        }.into_any(),
                        Answer::Ready(all) => view! {
                            <Rows label=tr!("siteKnowledge.note.relatedAria")>
                                {all.into_iter().take(SHOWN).map(row).collect_view()}
                            </Rows>
                        }.into_any(),
                    }}
                </Section>
            }}
        </Show>
    }
}

// ============================================================================
// What happened to it
// ============================================================================

fn word_of(change: &str) -> String {
    match change {
        "created" => tr!("siteRest.note.change.created"),
        "updated" => tr!("siteRest.note.change.updated"),
        "confirmed" => tr!("siteRest.note.change.confirmed"),
        "status_changed" => tr!("siteRest.note.change.statusChanged"),
        "migrated" => tr!("siteRest.note.change.migrated"),
        "anchor_added" => tr!("siteRest.note.change.anchorAdded"),
        "anchor_removed" => tr!("siteRest.note.change.anchorRemoved"),
        "superseded" => tr!("siteRest.note.change.superseded"),
        "promoted" => tr!("siteRest.note.change.promoted"),
        _ => change.replace('_', " "),
    }
}

/// `{"from": "active", "to": "stale"}` is `active → stale`; the rest, its first words.
fn details_of(details: Option<serde_json::Value>) -> String {
    use serde_json::Value;
    let plain = |it: &Value| match it {
        Value::String(it) => Some(it.clone()),
        Value::Bool(_) | Value::Number(_) => Some(it.to_string()),
        _ => None,
    };
    let Some(Value::Object(details)) = &details else {
        return details.as_ref().and_then(plain).unwrap_or_default();
    };
    let of = |name: &str| details.get(name).and_then(plain);
    if let (Some(from), Some(to)) = (of("from"), of("to")) {
        return format!("{from} → {to}");
    }
    of("reason").unwrap_or_else(|| {
        let known = details
            .iter()
            .filter_map(|(name, it)| Some(format!("{}: {}", name.replace('_', " "), plain(it)?)));
        known.take(3).collect::<Vec<_>>().join(" · ")
    })
}

#[component]
fn History(it: Memo<Option<NoteSeen>>) -> impl IntoView {
    let changes = Memo::new(move |_| {
        let mut changes = it
            .read()
            .as_ref()
            .map(|it| it.changes.clone())
            .unwrap_or_default();
        changes.sort_by_key(|it| std::cmp::Reverse(it.timestamp));
        changes
    });
    let row = |NoteChangeSeen {
                   timestamp,
                   change_type,
                   details,
                   actor,
               }: NoteChangeSeen| {
        view! {
            <Row title=word_of(&change_type) says=details_of(details)
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=timestamp.timestamp_millis() /> })
                facts=ViewFnOnce::from(move || (!actor.is_empty()).then(|| view! { <Fact says=tr!("siteKnowledge.shared.by", who = actor) /> })) />
        }
    };
    view! {
        <Show when=move || !changes.read().is_empty()>
            <Section title=tr!("siteKnowledge.note.history") count=Signal::derive(move || Some(changes.read().len()))>
                {move || {
                    let changes = changes.get();
                    view! { <Rows label=tr!("siteKnowledge.note.historyAria")>{changes.into_iter().map(row).collect_view()}</Rows> }
                }}
            </Section>
        </Show>
    }
}

fn details(note: NoteSeen) -> Vec<(String, AnyView)> {
    let when = |ms: i64, by: Option<String>| {
        let by = by
            .filter(|by| !by.is_empty())
            .map(|by| format!(" · {by}"))
            .unwrap_or_default();
        said(format!("{}{by}", in_full(&Moment::at(ms))))
    };
    let mut all = vec![
        (
            tr!("siteKnowledge.note.type"),
            view! { <Kind of=note.note_type /> }.into_any(),
        ),
        (
            tr!("siteKnowledge.note.createdLabel"),
            when(note.created_at.timestamp_millis(), Some(note.created_by)),
        ),
    ];
    if let Some(at) = note.last_confirmed_at {
        all.push((
            tr!("siteKnowledge.note.lastConfirmed"),
            when(at.timestamp_millis(), note.last_confirmed_by),
        ));
    }
    let scope = scope_of(&note.scope).unwrap_or_default();
    let project = match note.project_id {
        Some(id) => view! { <code>{id.to_string()}</code> }.into_any(),
        None => said(tr!("siteKnowledge.note.globalProject")),
    };
    all.extend([
        (tr!("siteKnowledge.note.scope"), said(scope)),
        (tr!("siteKnowledge.note.project"), project),
        (
            tr!("siteKnowledge.note.idLabel"),
            view! { <code>{note.id.to_string()}</code> }.into_any(),
        ),
    ]);
    all
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_change_is_said_in_a_few_words() {
        assert_eq!(
            details_of(Some(json!({"from": "active", "to": "stale"}))),
            "active → stale"
        );
        assert_eq!(
            details_of(Some(json!({"reason": "it moved", "n": 3}))),
            "it moved"
        );
        assert_eq!(
            details_of(Some(json!({"old_path": "a.rs", "n": 3, "x": {}}))),
            "n: 3 · old path: a.rs"
        );
        assert_eq!(details_of(Some(json!("by hand"))), "by hand");
        assert_eq!(details_of(None), "");
    }
}
