//! One file: what it holds, what it uses and what leans on it, what is known of it, and how it changed.

use icondata_lu as lu;
use leptos::either::Either;
use leptos::prelude::*;
use po_contract::code::{
    Call, Calls, ChangedWith, FileChange, FileHolds, FileLinks, FunctionOfFile, LinkedFile, Weight,
};
use po_contract::events::EntityType;
use po_contract::notes::{NoteSeen, NotesAround};

use super::types::Lineage;
use super::watch::level;
use super::{FileRow, Of, code, file_at, inside, split};
use crate::api::{self, encoded, with_query};
use crate::live;
use crate::moment::{Moment, Recency, by_recency, instant};
use crate::nav::Concept;
use crate::pages::operations::show;
use crate::reading::{Answer, reading};
use crate::shell::Here;
use crate::ui::{
    Empty, Fact, ListGroup, Page, Prose, RelativeTime, Row, Rows, RowsToCome, Section, Sheet,
    TryAgain, copied, icon, use_notices, words,
};
use crate::{tr, trn};

/// The commits that are read, and the files that changed with this one.
const COMMITS: &str = "50";
const WITH: &str = "20";
/// So many times together, and it is not by chance.
const TOGETHER: &str = "2";
/// More of a kind than this are folded: the first ones stay (as many as `po.css` leaves of `.po-code-list--first`).
const SHOWN: usize = 12;
const FIRST: usize = 8;

/// What of the file is looked at closer.
#[derive(Clone, PartialEq)]
enum Closer {
    Function(Box<FunctionOfFile>),
    Type(String),
}

#[component]
pub fn OneFile(project: String, path: String) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let of = {
        let project = project.clone();
        Memo::new(move |_| {
            let all = here.projects.ready().unwrap_or_default();
            let it = all.iter().find(|it| it.slug == project);
            it.map(Of::from).unwrap_or_else(|| Of {
                slug: project.clone(),
                ..Of::default()
            })
        })
    };
    let asked = path.clone();
    let holds = reading(move || {
        live.follow(EntityType::Project);
        let project = Some(&*project).filter(|it| !it.is_empty());
        let at = format!("/api/code/symbols/{}", encoded(&asked));
        let at = with_query(&at, &[("project_slug", project)]);
        async move { api::get::<FileHolds>(&at).await }
    });
    let short = {
        let path = path.clone();
        Memo::new(move |_| {
            let whole = holds.ready().map_or_else(|| path.clone(), |it| it.path);
            inside(&whole, &of.read().root).to_string()
        })
    };
    let back = move || {
        let to = Concept::Code.at(&here.slug.read());
        match of.with(|it| it.slug.clone()) {
            slug if slug.is_empty() => to,
            slug => format!("{to}?project={}", encoded(&slug)),
        }
    };
    // What the graph does not have, nothing more can be said of.
    let body = move || match holds.get() {
        Answer::Waiting => view! { <RowsToCome rows=6 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| holds.again());
            view! { <TryAgain title=tr!("front.code.notRead") why=why again=again /> }.into_any()
        }
        Answer::Ready(it) => view! { <Known it=it of=of.get() /> }.into_any(),
    };
    let name = split(&path).0.to_string();
    let notices = use_notices();
    let copies = move |_| copied(notices, short.get_untracked(), tr!("front.code.copied"));
    view! {
        <Page title=name action=ViewFnOnce::from(move || view! {
            <a class="vw-bouton" href=back>{icon(lu::LuArrowLeft)}{Concept::Code.name()}</a>
        }) under=ViewFnOnce::from(move || view! {
            <p class="po-code-place">{move || code(short.get())}
                <button type="button" class="po-icon-button" aria-label=tr!("front.code.copy") title=tr!("front.code.copy") on:click=copies>{icon(lu::LuCopy)}</button></p>
        })>{body}</Page>
    }
}

/// All that is known of a file that the graph has.
#[component]
fn Known(it: FileHolds, of: Of) -> impl IntoView {
    let live = live::using();
    let path = StoredValue::new(it.path.clone());
    let kept = StoredValue::new(of);
    let closer = RwSignal::new(None::<Closer>);
    let links = reading(move || {
        live.follow(EntityType::Project);
        let at = format!("/api/code/dependencies/{}", encoded(&path.read_value()));
        async move { api::get::<FileLinks>(&at).await }
    });
    let weight = reading(move || {
        let (path, slug) = (path.get_value(), kept.get_value().slug);
        let query = [
            ("project_slug", Some(&*slug)),
            ("node_path", Some(&*path)),
            ("node_type", Some("file")),
        ];
        let at = with_query("/api/code/node-importance", &query);
        // It is measured among the files of a project: of none, it is not.
        let is_known = !slug.is_empty();
        async move {
            match is_known {
                true => api::get::<Weight>(&at).await.map(Some),
                false => Ok(None),
            }
        }
    });
    let changes = reading(move || {
        live.follow(EntityType::Commit);
        let query = [
            ("path", Some(&**path.read_value())),
            ("limit", Some(COMMITS)),
        ];
        let at = with_query("/api/files/history", &query);
        async move { api::get::<Vec<FileChange>>(&at).await }
    });
    let with = reading(move || {
        live.follow(EntityType::Commit);
        let query = [
            ("path", Some(&**path.read_value())),
            ("limit", Some(WITH)),
            ("min_count", Some(TOGETHER)),
        ];
        let at = with_query("/api/files/co-changers", &query);
        async move { api::get::<Vec<ChangedWith>>(&at).await }
    });
    let notes = reading(move || {
        live.follow(EntityType::Note);
        let query = [
            ("entity_type", Some("file")),
            ("entity_id", Some(&**path.read_value())),
            ("max_depth", Some("1")),
        ];
        let at = with_query("/api/notes/context", &query);
        async move { api::get::<NotesAround>(&at).await }
    });

    let language = it.language.clone();
    let stands = move || {
        let it = weight.ready().flatten()?;
        let risk = it.risk_level.as_deref().map(|said| {
            let (tone, says) = level(said);
            let says = tr!("code.healthTab.riskLevel", level = says);
            view! { <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</span> }
        });
        let group = it.fabric_metrics.fabric_community_label;
        let group = group.filter(|it| !it.trim().is_empty());
        Some(
            view! { {risk}{group.map(|says| view! { <Fact drawing=lu::LuGroup title=tr!("code.communities.title") says=says /> })} },
        )
    };

    let linked = show(links, move |it: FileLinks| {
        let part = |title: String, says: String, all: Vec<LinkedFile>, none: String| {
            let n = all.len();
            let row = |it: LinkedFile| view! { <FileRow of=kept.get_value() path=it.path /> };
            let rows = all.into_iter().map(row).collect_view();
            let list = match n {
                0 => Either::Left(view! { <p class="po-hint">{none}</p> }),
                _ => Either::Right(folded(title.clone(), n, rows.into_any())),
            };
            view! { <Section title=title says=says count=Signal::stored(Some(n).filter(|n| *n > 0))>{list}</Section> }
        };
        let reached = it.impact_radius.len();
        let says = (reached > it.imported_by.len())
            .then(|| trn!("front.code.reach.one", "front.code.reach.other", reached));
        view! {
            {part(tr!("front.code.usedBy"), says.unwrap_or_default(), it.imported_by, tr!("front.code.usedByNone"))}
            {part(tr!("front.code.uses"), String::new(), it.imports, tr!("front.code.usesNone"))}
        }
        .into_any()
    });
    let said = move || {
        let it = notes.ready()?;
        let n = it.direct_notes.len();
        let row = move |it: NoteSeen| {
            let here = Here::using();
            let title = words::title(&it.content).unwrap_or_default();
            view! { <Row title=title href=here.one(Concept::Notes, it.id) trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=it.created_at.timestamp_millis() /> }) /> }
        };
        let rows = it.direct_notes.into_iter().map(row).collect_view();
        let list = match n {
            0 => view! { <p class="po-hint">{tr!("front.code.notesNone")}</p> }.into_any(),
            _ => folded(Concept::Notes.name(), n, rows.into_any()).into_any(),
        };
        Some(
            view! { <Section title=tr!("front.code.known") count=Signal::stored(Some(n).filter(|n| *n > 0))>{list}</Section> },
        )
    };
    let together = show(with, move |all: Vec<ChangedWith>| {
        if all.is_empty() {
            return ().into_any();
        }
        let n = all.len();
        let row = |it: ChangedWith| {
            let times = usize::try_from(it.count).unwrap_or_default();
            let times = trn!(
                "code.counts.coChange.one",
                "code.counts.coChange.other",
                times
            );
            let when = it.last_at.as_deref().and_then(instant);
            view! {
                <FileRow of=kept.get_value() path=it.path trailing=ViewFnOnce::from(move || when.map(|ms| view! { <RelativeTime ms=ms /> }))
                    facts=ViewFnOnce::from(move || view! { <Fact says=times /> }) />
            }
        };
        let rows = all.into_iter().map(row).collect_view();
        view! {
            <Section title=tr!("code.history.togetherTitle") says=tr!("code.history.togetherDescription") count=Signal::stored(Some(n))>
                {folded(tr!("code.history.coChanged"), n, rows.into_any())}
            </Section>
        }
        .into_any()
    });
    let changed = show(changes, |all: Vec<FileChange>| {
        if all.is_empty() {
            return view! { <Empty title=tr!("code.history.none") says=tr!("front.code.historyNone") /> }.into_any();
        }
        let now = Moment::now();
        let when =
            |it: &FileChange| Recency::of(&Moment::at(it.timestamp.timestamp_millis()), &now);
        let group = |(when, all): (Recency, Vec<FileChange>)| {
            let n = all.len();
            let rows = all
                .into_iter()
                .map(|it| view! { <Change it=it /> })
                .collect_view();
            view! { <ListGroup title=when.title() count=n>{rows}</ListGroup> }
        };
        by_recency(all, when)
            .into_iter()
            .map(group)
            .collect_view()
            .into_any()
    });
    let look = move || {
        let close = Callback::new(move |()| closer.set(None));
        Some(match closer.get()? {
            Closer::Function(it) => {
                view! { <OneFunction it=*it of=kept.get_value() close=close /> }.into_any()
            }
            Closer::Type(name) => view! {
                <Sheet title=name.clone() on_close=close actions=|| ()>
                    <div class="po-code-closer"><Lineage name=name of=Some(kept.get_value()).filter(|it| !it.slug.is_empty()) projects=vec![] /></div>
                </Sheet>
            }
            .into_any(),
        })
    };
    view! {
        <p class="po-code-stands"><Fact says=language />{stands}</p>
        <Holds it=it closer=closer />
        {linked}
        {said}
        {together}
        <Section title=tr!("front.code.history")>{changed}</Section>
        {look}
    }
}

/// A list that is short is there; of a long one, what comes first, and all of it when one asks for it.
fn folded(title: String, n: usize, rows: AnyView) -> impl IntoView {
    let is_whole = RwSignal::new(n <= SHOWN);
    let left = move || {
        (!is_whole.get()).then(|| {
        let says = tr!("code.common.showMore", remaining = n - FIRST);
        view! { <button type="button" class="vw-bouton vw-bouton--petit po-more" on:click=move |_| is_whole.set(true)>{says}</button> }
    })
    };
    view! {
        <div class="po-code-list" class:po-code-list--first=move || !is_whole.get()><Rows label=title>{rows}</Rows>{left}</div>
    }
}

/// What it holds: each leads to what it is linked to.
#[component]
fn Holds(it: FileHolds, closer: RwSignal<Option<Closer>>) -> impl IntoView {
    let kinds = [
        it.structs
            .iter()
            .map(|it| it.name.clone())
            .collect::<Vec<_>>(),
        it.traits,
        it.enums,
    ];
    let types: Vec<String> = kinds.into_iter().flatten().collect();
    let (many_types, many) = (types.len(), it.functions.len());
    if many_types + many == 0 {
        return view! { <p class="po-hint">{tr!("front.code.holdsNone")}</p> }.into_any();
    }
    let one = move |name: String| {
        let named = name.clone();
        view! {
            <li><button type="button" dir="ltr" on:click=move |_| closer.set(Some(Closer::Type(named.clone())))>{name}</button></li>
        }
    };
    let types = types.into_iter().map(one).collect_view();
    let mut functions = it.functions;
    functions.sort_by_key(|it| it.line);
    let row = move |it: FunctionOfFile| {
        let kept = it.clone();
        let says = it.docstring.as_deref().map(words::gist);
        let (line, is_public) = (it.line, it.is_public);
        let class = if is_public {
            "po-code-function"
        } else {
            "po-code-function po-code-function--own"
        };
        view! {
            <li class=class>
                <button type="button" on:click=move |_| closer.set(Some(Closer::Function(Box::new(kept.clone()))))>
                    {code(it.name)}{says.map(|says| view! { <span dir="auto">{says}</span> })}
                </button>
                <small>{tr!("front.code.line", n = line)}</small>
            </li>
        }
    };
    let functions = functions.into_iter().map(row).collect_view();
    let list = view! { <ul class="po-code-functions">{functions}</ul> };
    let list = match many > SHOWN {
        true => Either::Left(view! {
            <details class="po-group"><summary><h2>{trn!("code.counts.function.one", "code.counts.function.other", many)}</h2></summary>{list}</details>
        }),
        false => Either::Right(list),
    };
    view! {
        <Section title=tr!("front.code.holds")>
            {(many_types > 0).then(|| view! { <ul class="po-code-names po-code-names--lead">{types}</ul> })}
            {(many > 0).then_some(list)}
        </Section>
    }
    .into_any()
}

#[component]
fn Change(it: FileChange) -> impl IntoView {
    let (when, short) = (
        it.timestamp.timestamp_millis(),
        it.hash.chars().take(7).collect::<String>(),
    );
    let first = it.message.lines().next().unwrap_or_default().to_string();
    let counted = |n: Option<i64>, sign: char, class: &'static str| {
        let n = n.filter(|n| *n > 0)?;
        Some(view! { <span class=class>{format!("{sign}{n}")}</span> })
    };
    let (more, less) = (
        counted(it.additions, '+', "po-tone--success"),
        counted(it.deletions, '−', "po-tone--danger"),
    );
    view! {
        <Row title=first trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
            facts=ViewFnOnce::from(move || view! { {code(short)}<Fact says=it.author /><span class="po-code-diff" dir="ltr">{more}{less}</span> }) />
    }
}

/// A function: how it is called, what it says, who calls it and what it calls.
#[component]
fn OneFunction(it: FunctionOfFile, of: Of, close: Callback<()>) -> impl IntoView {
    let here = Here::using();
    let (name, slug) = (it.name.clone(), of.slug.clone());
    let read = reading(move || {
        let query = [
            ("function", Some(&*name)),
            ("depth", Some("1")),
            ("project_slug", Some(&*slug).filter(|it| !it.is_empty())),
        ];
        let at = with_query("/api/code/callgraph", &query);
        async move { api::get::<Calls>(&at).await }
    });
    let of = StoredValue::new(of);
    let calls = show(read, move |it| {
        let part = |title: String, all: Vec<Call>, none: String| {
            let one = |it: Call| {
                let of = of.get_value();
                let file = split(inside(&it.file_path, &of.root)).0.to_string();
                let href = move || file_at(here, &of.slug, &it.file_path);
                view! { <li>{code(it.name)}<a class="po-link" href=href dir="ltr">{file}</a></li> }
            };
            let n = all.len();
            let all = all.into_iter().map(one).collect_view();
            view! {
                <h3>{title}{(n > 0).then(|| view! { <small>{n}</small> })}</h3>
                {match n {
                    0 => Either::Left(view! { <p class="po-hint">{none}</p> }),
                    _ => Either::Right(view! { <ul class="po-code-steps">{all}</ul> }),
                }}
            }
        };
        // Those of the same name in other files are counted with it: a call names a function, and not where it is.
        let others = it.defined_in.len().saturating_sub(1);
        view! {
            {(others > 0).then(|| view! { <p class="po-hint">{trn!("front.code.sameName.one", "front.code.sameName.other", others)}</p> })}
            {part(tr!("front.code.callers"), it.caller_details, tr!("front.code.callersNone"))}
            {part(tr!("front.code.callees"), it.callee_details, tr!("front.code.calleesNone"))}
        }
        .into_any()
    });
    let says = it.docstring.filter(|it| !it.trim().is_empty());
    view! {
        <Sheet title=it.name on_close=close actions=|| ()>
            <div class="po-code-closer">
                <pre class="po-code-lines" dir="ltr" tabindex="0">{it.signature}</pre>
                {says.map(|says| view! { <Prose text=Signal::stored(says) /> })}
                {calls}
            </div>
        </Sheet>
    }
}
