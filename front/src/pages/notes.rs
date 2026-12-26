use gloo_net::http::Method;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::notes::{
    NoteChanged, NoteFound, NoteImportance, NoteInvalidated, NoteScope, NoteSeen, NoteStatus,
    NoteType, NoteWritten,
};
use po_contract::rfcs::RfcContent;
use serde::de::DeserializeOwned;
use uuid::Uuid;

use super::proposals::says_of;
use crate::address::{keep, settle};
use crate::api::{self, Asked, with_query};
use crate::live;
use crate::nav::Concept;
use crate::reading::{Answer, Known, Paged, Pages, Reading, Shape, paged, reading};
use crate::shell::{Here, PageOf};
use crate::ui::{
    Action, Choice, Each, Empty, Explained, Fact, Field, FilterBar, Form, More, Notices, Page,
    RelativeTime, Row, RowMenu, Rows, RowsToCome, Select, Selection, Sheet, Status, StatusChoice,
    TextArea, Tick, TickedBar, Tone, TryAgain, icon, percent, shown, use_notices, words,
};
use crate::{tr, trn};

/// How many are read at once.
const AT_ONCE: usize = 50;
/// The filter that keeps everything.
const ALL: &str = "";
/// How the words are looked for: by what they mean, unless the address says so.
const EXACTLY: &str = "exact";

impl Known for NoteSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

/// Those that one writes by hand. A proposal is a note too, and has its own screen.
pub const KINDS: [NoteType; 7] = [
    NoteType::Guideline,
    NoteType::Gotcha,
    NoteType::Pattern,
    NoteType::Context,
    NoteType::Tip,
    NoteType::Observation,
    NoteType::Assertion,
];

pub fn word_of(kind: NoteType) -> String {
    match kind {
        NoteType::Guideline => tr!("forms.noteType.guideline"),
        NoteType::Gotcha => tr!("forms.noteType.gotcha"),
        NoteType::Pattern => tr!("forms.noteType.pattern"),
        NoteType::Context => tr!("forms.noteType.context"),
        NoteType::Tip => tr!("forms.noteType.tip"),
        NoteType::Observation => tr!("forms.noteType.observation"),
        NoteType::Assertion => tr!("forms.noteType.assertion"),
        NoteType::Rfc => tr!("nomenclature.proposals.singular"),
    }
}

fn drawing_of(kind: NoteType) -> (Icon, Tone) {
    match kind {
        NoteType::Guideline => (lu::LuBookOpen, Tone::Info),
        NoteType::Gotcha => (lu::LuTriangleAlert, Tone::Danger),
        NoteType::Pattern => (lu::LuShapes, Tone::Progress),
        NoteType::Context => (lu::LuInfo, Tone::Muted),
        NoteType::Tip => (lu::LuLightbulb, Tone::Success),
        NoteType::Observation => (lu::LuEye, Tone::Warning),
        NoteType::Assertion => (lu::LuShieldCheck, Tone::Warning),
        NoteType::Rfc => (lu::LuScrollText, Tone::Info),
    }
}

/// What a note is: a trap, a rule… The drawing alone has the colour.
#[component]
pub fn Kind(of: NoteType) -> impl IntoView {
    let (drawing, tone) = drawing_of(of);
    view! {
        <span class="po-fact"><span class=tone.class()>{icon(drawing)}</span><bdi>{word_of(of)}</bdi></span>
    }
}

pub fn title_of(note: &NoteSeen) -> String {
    if note.note_type == NoteType::Rfc {
        return RfcContent::of(&note.content).title;
    }
    words::title(&note.content).unwrap_or_else(|| tr!("nomenclature.notes.singular"))
}

/// What it says after its title.
fn says(note: &NoteSeen) -> String {
    match note.note_type {
        NoteType::Rfc => says_of(&RfcContent::of(&note.content).sections),
        _ => words::preview(&note.content),
    }
}

/// Where it is read: a proposal has a page of its own.
pub fn page_of(note: &NoteSeen) -> Concept {
    match note.note_type {
        NoteType::Rfc => Concept::Proposals,
        _ => Concept::Notes,
    }
}

/// Changes a note, and says so. The list and the page of one use it.
pub fn change(
    notices: Notices,
    id: Uuid,
    change: NoteChanged,
    done: String,
    failed: impl FnOnce() + 'static,
) {
    leptos::task::spawn_local(async move {
        match api::change(Method::PATCH, &at(id), Some(&change)).await {
            Ok(()) => notices.done(done),
            Err(why) => {
                leptos::logging::warn!("{}", why.said());
                notices.failed(tr!("siteKnowledge.note.updateFailed"));
                failed();
            }
        }
    });
}

pub fn at(id: Uuid) -> String {
    format!("/api/notes/{id}")
}

/// Somebody says that it still holds.
pub fn confirm(notices: Notices, id: Uuid, then: impl FnOnce() + 'static) {
    leptos::task::spawn_local(async move {
        match api::change(Method::POST, &format!("{}/confirm", at(id)), None::<&()>).await {
            Ok(()) => {
                notices.done(tr!("siteKnowledge.notes.confirmed"));
                then();
            }
            Err(why) => {
                leptos::logging::warn!("{}", why.said());
                notices.failed(tr!("siteKnowledge.notes.confirmFailed"));
            }
        }
    });
}

#[component]
pub fn Notes() -> impl IntoView {
    let (here, live, notices) = (Here::using(), live::using(), use_notices());
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, how, kind, status) = (kept("q"), kept("by"), kept("type"), kept("status"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([
        ("q", looked_for),
        ("by", how),
        ("type", kind),
        ("status", status),
    ]);
    let exactly = Memo::new(move |_| *how.read() == EXACTLY);

    let notes = paged(AT_ONCE, move || {
        live.follow(EntityType::Note);
        let (slug, kind, status) = (here.slug.get(), kind.get(), status.get());
        move |offset: usize, limit: usize| {
            let (offset, limit) = (offset.to_string(), limit.to_string());
            let kept = |value: &str| Some(value.to_string()).filter(|it| !it.is_empty());
            let (kind, status) = (kept(&kind), kept(&status));
            let query = [
                ("workspace_slug", Some(&*slug)),
                ("offset", Some(&*offset)),
                ("limit", Some(&*limit)),
                ("note_type", kind.as_deref()),
                ("status", status.as_deref()),
            ];
            let at = with_query("/api/notes", &query);
            async move { page(&at).await }
        }
    });
    // By what they mean: the server looks for them, in every note.
    let alike = Memo::new(move |_| {
        let words = looked_for.read();
        (!exactly.get() && !words.trim().is_empty()).then(|| words.trim().to_string())
    });
    let found = reading(move || {
        live.follow(EntityType::Note);
        let at = alike.get().map(|words| {
            let query = [
                ("query", Some(&*words)),
                ("workspace_slug", Some(&*here.slug.read())),
                ("limit", Some("20")),
            ];
            with_query("/api/notes/search-semantic", &query)
        });
        async move {
            let Some(at) = at else { return Ok(None) };
            api::get::<Vec<NoteFound>>(&at).await.map(Some)
        }
    });

    let kinds = KINDS.map(|it| Choice::new(it.to_string(), word_of(it)));
    let kinds = with_all(tr!("siteKnowledge.shared.allTypes"), kinds);
    let statuses = NoteStatus::all().into_iter();
    let statuses = statuses.map(|it| Choice::new(it.to_string(), it.word()));
    let statuses = with_all(tr!("siteKnowledge.shared.allStatuses"), statuses);
    let on = {
        let (kinds, statuses) = (kinds.clone(), statuses.clone());
        Signal::derive(move || {
            let chosen = |among: &[Choice], value: &str| {
                let known = among.iter().find(|it| it.value == value && value != ALL);
                known.map(|it| it.label.clone())
            };
            let on = [
                chosen(&kinds, &kind.read()),
                chosen(&statuses, &status.read()),
            ];
            on.into_iter().flatten().collect::<Vec<_>>()
        })
    };
    let clear = Callback::new(move |()| {
        kind.set(ALL.to_string());
        status.set(ALL.to_string());
    });
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };

    let ticked = Selection::default();
    // What one looks at changed: what was ticked before is not in sight.
    Effect::new(move |_| {
        kind.track();
        status.track();
        looked_for.track();
        ticked.clear();
    });
    // Word for word: in those that are read already.
    let kept_by_words = move |all: Vec<NoteSeen>| {
        let words = looked_for.read().trim().to_lowercase();
        if !exactly.get() || words.is_empty() {
            return all;
        }
        let holds = |it: &NoteSeen| {
            let holds = |text: &str| text.to_lowercase().contains(&words);
            holds(&it.content)
                || it.tags.iter().any(|tag| holds(tag))
                || holds(&word_of(it.note_type))
        };
        all.into_iter().filter(holds).collect()
    };
    let in_sight = Memo::new(move |_| match notes.state.get() {
        Answer::Ready(pages) => kept_by_words(pages.items),
        _ => Vec::new(),
    });
    let ids = Callback::new(move |()| in_sight.read().iter().map(Known::id).collect::<Vec<_>>());
    let has_more = Memo::new(move |_| {
        notes.state.with(|state| match state {
            Answer::Ready(pages) => pages.items.len() < pages.total,
            _ => false,
        })
    });

    let (writes, removes, invalid) = (
        RwSignal::new(false),
        RwSignal::new(Vec::<Uuid>::new()),
        RwSignal::new(None::<Uuid>),
    );
    let write = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--primaire" on:click=move |_| writes.set(true)>
                {icon(lu::LuPlus)}{tr!("siteKnowledge.notes.newNote")}
            </button>
        }
    };
    let nothing = move || {
        if looked_for.read().trim().is_empty() && on.read().is_empty() {
            return view! {
                <Empty title=tr!("siteKnowledge.notes.emptyTitle") says=tr!("siteKnowledge.notes.emptyDescription")
                    action=ViewFnOnce::from(write) />
            }
            .into_any();
        }
        view! {
            <Empty title=tr!("siteKnowledge.notes.noMatchTitle") says=tr!("siteKnowledge.notes.noMatchDescription")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=everything_again>{tr!("siteKnowledge.shared.clear")}</button>
                }) />
        }
        .into_any()
    };
    let row = move |note: NoteSeen, score: Option<f64>| {
        view! { <NoteRow note=note score=score notes=notes found=found ticked=ticked in_sight=ids invalid=invalid /> }
    };
    let listed = move |note: NoteSeen| row(note, None);
    let looked_up = move |found: NoteFound| row(found.note, Some(found.score));
    let shape = Memo::new(move |_| {
        let nothing = in_sight.read().is_empty() && !has_more.get();
        notes.state.with(|answer| Shape::of(answer, |_| nothing))
    });
    let how_many = move || {
        let (shown, total) = (in_sight.read().len(), notes.total().unwrap_or_default());
        if shown < total {
            tr!("siteKnowledge.notes.loadedOf", shown = shown, total = total)
        } else {
            trn!(
                "siteKnowledge.notes.totalNotes.one",
                "siteKnowledge.notes.totalNotes.other",
                total
            )
        }
    };
    let every = move || {
        let ids = ids.run(());
        ticked.among(&ids).len() == ids.len()
    };
    let all = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=6 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| notes.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing => nothing(),
        Shape::Something => view! {
            <div class="po-list-head">
                <span>{how_many}</span>
                <button type="button" class="po-link" on:click=move |_| ticked.all(&ids.run(()))>
                    {move || if every() { tr!("siteKnowledge.notes.deselectAll") } else { tr!("siteKnowledge.notes.selectAll") }}
                </button>
            </div>
            <Rows label=tr!("siteKnowledge.notes.notesAria")><Each of=in_sight row=listed /></Rows>
            <Show when=move || has_more.get()><More list=notes /></Show>
        }
        .into_any(),
    }
    };
    let alike_to_it = Signal::derive(move || found.ready().flatten().unwrap_or_default());
    let found_shape = Memo::new(move |_| {
        found.state.with(|answer| match answer {
            // The answer of before: one did not look for anything.
            Answer::Ready(None) => Shape::Waiting,
            answer => Shape::of(answer, |found| found.as_ref().is_some_and(Vec::is_empty)),
        })
    });
    let looks = Memo::new(move |_| alike.read().is_some());
    let list = move || {
        if !looks.get() {
            return all();
        }
        match found_shape.get() {
            Shape::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
            Shape::Failed(why) => {
                let again = Callback::new(move |()| found.again());
                view! { <TryAgain title=tr!("siteKnowledge.notes.searchFailed") why=why again=again /> }.into_any()
            }
            Shape::Nothing => view! {
                <Empty title=tr!("siteKnowledge.notes.noMatchSemanticTitle") says=tr!("siteKnowledge.notes.noMatchSemanticDescription")
                    action=ViewFnOnce::from(move || view! {
                        <button type="button" class="vw-bouton" on:click=move |_| typed.set(String::new())>
                            {tr!("siteKnowledge.shared.clear")}
                        </button>
                    }) />
            }
            .into_any(),
            Shape::Something => view! {
                <div class="po-list-head"><span>{move || {
                    let n = alike_to_it.read().len();
                    trn!("siteKnowledge.notes.results.one", "siteKnowledge.notes.results.other", n)
                }}</span></div>
                <Rows label=tr!("siteKnowledge.notes.resultsAria")>
                    <Each of=alike_to_it row=looked_up />
                </Rows>
            }
            .into_any(),
        }
    };

    let count = Signal::derive(move || notes.total().filter(|_| alike.read().is_none()));
    let mode = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--petit po-mode"
                aria-label=move || {
                    let (by_sense, by_words) = (tr!("siteKnowledge.notes.modeWordSemantic"), tr!("siteKnowledge.notes.modeWordExact"));
                    let (mode, next) = if exactly.get() { (by_words, by_sense) } else { (by_sense, by_words) };
                    tr!("siteKnowledge.notes.modeAria", mode = mode, next = next)
                }
                on:click=move |_| how.set(if exactly.get_untracked() { String::new() } else { EXACTLY.to_string() })>
                {move || if exactly.get() { tr!("siteKnowledge.notes.modeExact") } else { tr!("siteKnowledge.notes.modeSemantic") }}
            </button>
        }
    };
    let hint = move || {
        (!typed.read().trim().is_empty()).then(|| {
            let says = if exactly.get() {
                tr!("siteKnowledge.notes.hintExact")
            } else {
                tr!("siteKnowledge.notes.hintSemantic")
            };
            view! { <p class="po-hint">{says}</p> }
        })
    };
    let (kinds, statuses) = (StoredValue::new(kinds), StoredValue::new(statuses));
    let remove = Callback::new(move |()| removes.set(ticked.among(&ids.run(()))));
    view! {
        <Page title=Concept::Notes.name() says=tr!("nomenclature.notes.description") count=count
            action=ViewFnOnce::from(write)
            under=ViewFnOnce::from(move || view! {
                <Explained key="notes" what=tr!("nomenclature.notes.what") why=tr!("nomenclature.notes.why")
                    different=tr!("nomenclature.notes.different") />
                <FilterBar words=typed hint=tr!("siteKnowledge.notes.searchLabel") on=on on_clear=clear beside=ViewFnOnce::from(mode)>
                    <Select label=tr!("siteKnowledge.shared.allTypes") choices=kinds.get_value() value=kind />
                    <Select label=tr!("siteKnowledge.shared.allStatuses") choices=statuses.get_value() value=status />
                </FilterBar>
                {hint}
            })>
            {list}
        </Page>
        <TickedBar count=Signal::derive(move || ticked.among(&ids.run(())).len()) selection=ticked on_delete=remove />
        <Show when=move || writes.get()>
            <Write open=writes title=tr!("siteKnowledge.notes.createNote") save=tr!("ui.create") on_written=Callback::new(move |_| {
                notices.done(tr!("siteKnowledge.notes.created"));
                notes.again();
            }) />
        </Show>
        {move || invalid.get().map(|id| view! {
            <Invalidate id=id on_close=Callback::new(move |()| invalid.set(None)) on_done=Callback::new(move |()| {
                notes.again();
                found.again();
            }) />
        })}
        <Show when=move || !removes.read().is_empty()>
            <RemoveAll ids=removes on_done=Callback::new(move |()| { ticked.clear(); notes.again(); }) />
        </Show>
    }
}

pub fn with_all(all: String, choices: impl IntoIterator<Item = Choice>) -> Vec<Choice> {
    std::iter::once(Choice::new(ALL, all))
        .chain(choices)
        .collect()
}

pub async fn page<T: DeserializeOwned>(at: &str) -> Asked<Pages<T>> {
    let PageOf { items, total } = api::get(at).await?;
    Ok(Pages { items, total })
}

/// Where it holds, when it is not everywhere in the project.
pub fn place_of(scope: &NoteScope) -> Option<&str> {
    match scope {
        NoteScope::Workspace | NoteScope::Project => None,
        NoteScope::Module(at)
        | NoteScope::File(at)
        | NoteScope::Function(at)
        | NoteScope::Struct(at)
        | NoteScope::Trait(at) => Some(at),
    }
}

#[component]
fn NoteRow(
    note: NoteSeen,
    /// How near it is of what is looked for.
    score: Option<f64>,
    notes: Paged<NoteSeen>,
    found: Reading<Option<Vec<NoteFound>>>,
    ticked: Selection,
    in_sight: Callback<(), Vec<Uuid>>,
    invalid: RwSignal<Option<Uuid>>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = note.id;
    let amend = move |how: fn(&mut NoteSeen, NoteStatus), status: NoteStatus| {
        notes.amend(id, |it| how(it, status));
        found.amend(|found| {
            let found = found.iter_mut().flatten();
            for it in found.filter(|it| it.note.id == id) {
                how(&mut it.note, status);
            }
        });
    };
    let choose = Callback::new(move |status: NoteStatus| {
        let changed = NoteChanged {
            status: Some(status),
            ..Default::default()
        };
        let done = tr!("siteKnowledge.notes.statusChanged", status = status.word());
        change(notices, id, changed, done, move || {
            notes.again();
            found.again();
        });
        amend(|it, status| it.status = status, status);
    });
    let delete = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    notes.again();
                    found.again();
                    notices.done(tr!("siteKnowledge.notes.noteDeleted"));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let still_holds = move || {
        confirm(notices, id, move || {
            amend(
                |it, status| (it.status, it.staleness_score) = (status, 0.0),
                NoteStatus::Active,
            );
        });
    };
    let actions = vec![
        Action::new(tr!("siteKnowledge.notes.confirm"), lu::LuCheck, still_holds),
        Action::new(
            tr!("siteKnowledge.notes.invalidate"),
            lu::LuCircleX,
            move || invalid.set(Some(id)),
        ),
        Action::new(
            tr!("siteKnowledge.notes.deleteAction"),
            lu::LuTrash2,
            delete,
        )
        .once_sure(
            tr!("siteKnowledge.notes.deleteNoteTitle"),
            tr!("siteKnowledge.notes.deleteNoteDescription"),
        ),
    ];
    let title = title_of(&note);
    let (of, menu_of) = (
        tr!("siteKnowledge.notes.selectRow", title = title),
        title.clone(),
    );
    let over = matches!(note.status, NoteStatus::Archived | NoteStatus::Obsolete);
    // What is over waits for nobody, however much it mattered.
    let tone = match note.importance {
        _ if over => Tone::Muted,
        NoteImportance::Critical => Tone::Danger,
        _ => note.status.tone(),
    };
    let when = note.created_at.timestamp_millis();
    view! {
        <Row title=title href=here.one(page_of(&note), id) says=says(&note)
            tone=Signal::stored(tone) over=Signal::stored(over)
            leading=ViewFnOnce::from(move || score.is_none().then(|| view! {
                <Tick id=id of=of selection=ticked shown=in_sight />
            }))
            trailing=ViewFnOnce::from(move || match score {
                Some(score) => view! { <span class="po-when" title=tr!("siteKnowledge.notes.semanticMatch")>{percent(score)}</span> }.into_any(),
                None => view! { <RelativeTime ms=when /> }.into_any(),
            })
            facts=ViewFnOnce::from(move || view! {
                <StatusChoice status=Signal::stored(note.status) on_choice=choose />
                {shown(&note.importance)}
                {(note.staleness_score > 0.5).then(|| view! {
                    <Fact says=tr!("siteKnowledge.notes.stale", percent = percent(note.staleness_score)) />
                })}
                {note.superseded_by.is_some().then(|| view! { <Fact says=tr!("siteKnowledge.notes.superseded") /> })}
                <Kind of=note.note_type />
                {place_of(&note.scope).map(|at| view! { <Fact drawing=lu::LuFileCode title=at says=at /> })}
                {(!note.anchors.is_empty()).then(|| view! {
                    <Fact drawing=lu::LuLink2 says=trn!("siteKnowledge.notes.links.one", "siteKnowledge.notes.links.other", note.anchors.len()) />
                })}
                <Tags tags=note.tags />
                {score.map(|_| view! { <RelativeTime ms=when /> })}
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

/// The first ones, and how many are left. Those that say where a proposal stands are not of its author.
#[component]
pub fn Tags(mut tags: Vec<String>) -> impl IntoView {
    const SHOWN: usize = 3;
    tags.retain(|tag| !tag.starts_with("rfc-run:") && !tag.starts_with("rfc-status:"));
    let said = |tags: &[String]| {
        tags.iter()
            .map(|tag| format!("#{tag}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let mut says = said(&tags[..tags.len().min(SHOWN)]);
    if tags.len() > SHOWN {
        says.push_str(&format!(" +{}", tags.len() - SHOWN));
    }
    (!tags.is_empty()).then(|| view! { <Fact drawing=lu::LuTag title=said(&tags) says=says /> })
}

// ============================================================================
// Writing one
// ============================================================================

fn tags_in(typed: &str) -> Vec<String> {
    let tags = typed
        .split(',')
        .map(|tag| tag.trim().trim_start_matches('#').to_string());
    tags.filter(|tag| !tag.is_empty()).collect()
}

fn importances() -> Vec<Choice> {
    let all = NoteImportance::all().into_iter();
    all.map(|it| Choice::new(it.to_string(), it.word()))
        .collect()
}

/// A note to write: a new one, or one that takes the place of `after`.
#[component]
pub fn Write(
    open: RwSignal<bool>,
    #[prop(into)] title: String,
    #[prop(into)] save: String,
    #[prop(optional)] after: Option<NoteSeen>,
    on_written: Callback<NoteSeen>,
) -> impl IntoView {
    let here = Here::using();
    let replaces = after.as_ref().map(|it| it.id);
    let known =
        |say: fn(&NoteSeen) -> String| RwSignal::new(after.as_ref().map(say).unwrap_or_default());
    let project = known(|it| it.project_id.map(|id| id.to_string()).unwrap_or_default());
    let importance = known(|it| it.importance.to_string());
    let content = known(|it| it.content.clone());
    let tags = known(|it| it.tags.join(", "));
    let kind = RwSignal::new(
        after
            .as_ref()
            .map_or(NoteType::Guideline, |it| it.note_type)
            .to_string(),
    );
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));

    let projects = Signal::derive(move || {
        let known = here.projects.ready().unwrap_or_default().into_iter();
        let known = known.map(|it| Choice::new(it.id.to_string(), it.name));
        with_all(tr!("forms.globalProject"), known)
    });
    let kinds: Vec<_> = KINDS
        .map(|it| Choice::new(it.to_string(), word_of(it)))
        .into();
    let importances = with_all(tr!("forms.default"), importances());
    let save_it = move || {
        let says = content.read_untracked().trim().to_string();
        if says.is_empty() {
            return wrong.set(Some(tr!("forms.error.content")));
        }
        busy.set(true);
        let written = NoteWritten {
            project_id: project.read_untracked().parse().ok(),
            note_type: kind.read_untracked().parse().unwrap_or(NoteType::Guideline),
            content: says,
            importance: importance.read_untracked().parse().ok(),
            tags: Some(tags_in(&tags.read_untracked())),
        };
        let at = match replaces {
            Some(id) => format!("{}/supersede", at(id)),
            None => "/api/notes".to_string(),
        };
        leptos::task::spawn_local(async move {
            match api::write::<NoteSeen>(Method::POST, &at, &written).await {
                Ok(note) => {
                    open.try_set(false);
                    on_written.try_run(note);
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    view! {
        <Form title=title save=save open=open busy=busy on_save=save_it>
            {replaces.map(|_| view! { <p class="po-sheet-text">{tr!("forms.note.supersedeIntro")}</p> })}
            {replaces.is_none().then(|| view! {
                <Select label=tr!("forms.field.project") choices=projects value=project titled=true />
            })}
            <div class="po-form-pair">
                <Select label=tr!("forms.field.type") choices=kinds value=kind titled=true />
                <Select label=tr!("forms.field.importance") choices=importances value=importance titled=true />
            </div>
            <TextArea label=tr!("forms.note.contentMarkdown") hint=tr!("forms.placeholder.noteContent") value=content error=wrong
                rows=8 autofocus=true />
            <Field label=tr!("forms.field.tags") hint=tr!("forms.placeholder.tags") value=tags />
        </Form>
    }
}

/// Changes what a note says.
#[component]
pub fn Rewrite(note: NoteSeen, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let id = note.id;
    let content = RwSignal::new(note.content);
    let importance = RwSignal::new(note.importance.to_string());
    let tags = RwSignal::new(note.tags.join(", "));
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let says = content.read_untracked().trim().to_string();
        if says.is_empty() {
            return wrong.set(Some(tr!("forms.error.content")));
        }
        busy.set(true);
        let change = NoteChanged {
            content: Some(says),
            importance: importance.read_untracked().parse().ok(),
            status: None,
            tags: Some(tags_in(&tags.read_untracked())),
        };
        leptos::task::spawn_local(async move {
            match api::change(Method::PATCH, &at(id), Some(&change)).await {
                Ok(()) => {
                    on_done.try_run(());
                    notices.done(tr!("siteKnowledge.note.updated"));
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
        <Form title=tr!("siteKnowledge.note.editTitle") save=tr!("siteKnowledge.note.save") open=open busy=busy on_save=save>
            <TextArea label=tr!("forms.note.contentMarkdown") value=content error=wrong rows=10 autofocus=true />
            <div class="po-form-pair">
                <Select label=tr!("forms.field.importance") choices=importances() value=importance titled=true />
                <Field label=tr!("forms.field.tags") hint=tr!("forms.placeholder.tags") value=tags />
            </div>
        </Form>
    }
}

/// Says that a note does not hold any more, and why.
#[component]
pub fn Invalidate(id: Uuid, on_close: Callback<()>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let (reason, open) = (RwSignal::new(String::new()), RwSignal::new(true));
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    Effect::new(move |_| {
        if !open.get() {
            on_close.run(());
        }
    });
    let save = move || {
        let reason = reason.read_untracked().trim().to_string();
        if reason.is_empty() {
            return wrong.set(Some(tr!("forms.error.reason")));
        }
        busy.set(true);
        leptos::task::spawn_local(async move {
            let at = format!("{}/invalidate", at(id));
            match api::change(Method::POST, &at, Some(&NoteInvalidated { reason })).await {
                Ok(()) => {
                    on_done.try_run(());
                    notices.done(tr!("siteKnowledge.notes.invalidated"));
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
        <Form title=tr!("siteKnowledge.notes.invalidateTitle") save=tr!("siteKnowledge.notes.invalidate") open=open busy=busy on_save=save>
            <p class="po-sheet-text">{tr!("forms.note.invalidateIntro")}</p>
            <TextArea label=tr!("forms.field.reason") hint=tr!("forms.placeholder.invalidateReason") value=reason error=wrong
                autofocus=true />
        </Form>
    }
}

/// Removes those that are ticked, one after the other. What stops it is said, and what is left stays ticked.
#[component]
fn RemoveAll(ids: RwSignal<Vec<Uuid>>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let all = ids.get_untracked();
    let count = all.len();
    let done = RwSignal::new(None::<usize>);
    let close = Callback::new(move |()| {
        if done.get_untracked().is_none() {
            ids.set(Vec::new());
        }
    });
    let sure = move |_| {
        let all = all.clone();
        done.set(Some(0));
        leptos::task::spawn_local(async move {
            for (n, id) in all.into_iter().enumerate() {
                match api::change(Method::DELETE, &at(id), None::<&()>).await {
                    // Somebody else removed it meanwhile.
                    Err(why) if !why.is_not_found() => {
                        notices.failed(why.said());
                        break;
                    }
                    _ => done.try_set(Some(n + 1)),
                };
            }
            let n = done.try_get_untracked().flatten().unwrap_or(count);
            if n != 0 {
                notices.done(trn!(
                    "siteKnowledge.notes.deleted.one",
                    "siteKnowledge.notes.deleted.other",
                    n
                ));
            }
            on_done.try_run(());
            ids.try_set(Vec::new());
        });
    };
    let busy = move || done.get().is_some();
    let label = move || match done.get() {
        Some(n) => format!("{} {n}/{count}", tr!("ui.bulk.deleting")),
        None => tr!("ui.delete"),
    };
    view! {
        <Sheet title=trn!("siteKnowledge.notes.bulkDeleteTitle.one", "siteKnowledge.notes.bulkDeleteTitle.other", count) on_close=close
            actions=move || view! {
                <button type="button" class="vw-bouton vw-bouton--fantome" disabled=busy on:click=move |_| close.run(())>{tr!("ui.cancel")}</button>
                <button type="button" class="vw-bouton vw-bouton--danger" disabled=busy on:click=sure>{label}</button>
            }>
            <p class="po-sheet-text">
                {trn!("siteKnowledge.notes.bulkDeleteDescription.one", "siteKnowledge.notes.bulkDeleteDescription.other", count)}
            </p>
        </Sheet>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tags_are_what_is_between_the_commas() {
        assert_eq!(tags_in(" rust, #graph ,, "), ["rust", "graph"]);
        assert!(tags_in("  ").is_empty());
    }

    #[test]
    fn a_kind_is_known_by_its_word_on_the_wire() {
        for kind in KINDS {
            assert_eq!(kind.to_string().parse(), Ok(kind));
        }
    }
}
