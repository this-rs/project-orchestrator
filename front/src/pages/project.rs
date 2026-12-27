use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::events::EntityType;
use po_contract::projects::{
    CreateReleaseRequest, KnownOfIt, ProjectWhole, ReleaseSeen, ReleaseStatus, Synced,
    UpdateReleaseRequest, WatchRequest, WatchStatus,
};
use po_contract::workspaces::{ProjectProfile, ProjectSeen};
use uuid::Uuid;

use super::objectives::ObjectivesOf;
use super::one::{One, Without, named_here};
use super::parts::{AddButton, Due, Nothing, a_day, filled, sends, takes_away};
use super::plans::{Done, PlansOf, how_far, of_it};
use super::projects::{Read, Write, at, delete, drawing_of, folder, word_of};
use crate::api::{self, encoded, with_query};
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{self, Concept, in_workspace};
use crate::reading::{Answer, Known, Reading, reading};
use crate::shell::{Here, PageOf};
use crate::tr;
use crate::ui::{
    Action, Each, Empty, Fact, Facts, Field, Form, Prose, RelativeTime, Row, RowMenu, Rows,
    RowsToCome, Section, StatusChoice, TextArea, Tone, TryAgain, copied, icon, percent,
    use_notices,
};

impl Known for ProjectWhole {
    fn id(&self) -> Uuid {
        self.project.id
    }
}

/// One project: its plans, what it goes toward, its releases, and what is known of it.
#[component]
pub fn Project() -> impl IntoView {
    let (live, slug) = (live::using(), named_here());
    let project = reading(move || {
        live.follow(EntityType::Project);
        let at = at(&slug.read());
        async move { api::get::<ProjectWhole>(&at).await }
    });
    let without = Without {
        not_there: tr!("projects.detail.loadFailed"),
        back: Concept::Projects.name(),
        failed: tr!("projects.detail.loadFailed"),
    };
    let title = |it: &ProjectWhole| it.project.name.clone();
    let page = move |id, it| view! { <Whole id=id it=it project=project /> };
    view! { <One of=project among=Concept::Projects title=title without=without page=page /> }
}

#[component]
fn Whole(
    id: Uuid,
    it: Memo<Option<ProjectWhole>>,
    project: Reading<ProjectWhole>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let its = Memo::new(move |_| it.read().as_ref().map(|it| it.project.clone()));
    // It is there: its page is only drawn with it. What it is called there does not change.
    let was = its.get_untracked();
    let slug = StoredValue::new(was.as_ref().map(|it| it.slug.clone()).unwrap_or_default());
    let title = Signal::derive(move || {
        let its = its.read();
        its.as_ref().map(|it| it.name.clone()).unwrap_or_default()
    });
    let with_code = Memo::new(move |_| {
        let its = its.read();
        its.as_ref()
            .is_some_and(|it| it.profile == ProjectProfile::Software)
    });
    let edits = RwSignal::new(None::<ProjectSeen>);
    let go = StoredValue::new_local(use_navigate());
    let remove = move || {
        let to = Concept::Projects.at(&here.slug.get_untracked());
        let at = at(&slug.read_value());
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at, None::<&()>).await {
                Ok(()) => {
                    here.projects.again();
                    notices.done(tr!("projects.detail.deleted"));
                    go.try_with_value(|go| go(nav::within(&to), Default::default()));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    // What is removed is named as it is called now.
    let menu = move || {
        its.get().map(|it| {
            let actions = vec![
                Action::new(tr!("projects.common.edit"), lu::LuPencil, move || {
                    edits.set(its.get_untracked())
                }),
                Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuHash, move || {
                    copied(notices, id.to_string(), tr!("siteKnowledge.note.copied"))
                }),
                delete(&it, remove),
            ];
            view! { <RowMenu of=title actions=actions /> }
        })
    };

    let done = how_far("project", move || vec![id]);
    let facts = move || {
        let its = its.get()?;
        let profile = its.profile;
        Some(view! {
            <Fact drawing=drawing_of(profile) says=word_of(profile) />
            <Done of=of_it(done, id) />
            <Read project=its />
        })
    };
    let description = Signal::derive(move || {
        let its = its.read();
        let its = its.as_ref().and_then(|it| it.description.clone());
        its.unwrap_or_default()
    });
    let details = move || {
        let WholeSeen { its, files } = WholeSeen::of(it.get()?);
        let when = |ms: i64| in_full(&Moment::at(ms)).into_any();
        let code = its.profile == ProjectProfile::Software;
        let place = folder(&its).map(|place| {
            let (shown, copies) = (place.to_string(), place.to_string());
            let copy = move |_| {
                copied(
                    notices,
                    copies.clone(),
                    tr!("projects.detail.pathCopied"),
                )
            };
            view! {
                <code>{shown}</code>
                <button type="button" class="po-icon-button" aria-label=tr!("projects.detail.copyPath")
                    title=tr!("projects.detail.copyPath") on:click=copy>{icon(lu::LuCopy)}</button>
            }
            .into_any()
        });
        let read = match its.last_synced {
            Some(at) => when(at.timestamp_millis()),
            None => tr!("projects.detail.never").into_any(),
        };
        let all = [
            (
                tr!("forms.field.type"),
                Some(word_of(its.profile).into_any()),
            ),
            (tr!("forms.projectProfile.folder.label"), place),
            (tr!("projects.detail.lastSynced"), code.then_some(read)),
            (
                tr!("front.projects.files"),
                code.then(|| files.to_string().into_any()),
            ),
            (
                tr!("forms.field.slug"),
                Some(view! { <code>{its.slug.clone()}</code> }.into_any()),
            ),
            (
                tr!("projects.detail.created"),
                Some(when(its.created_at.timestamp_millis())),
            ),
        ];
        let known = all.into_iter();
        let known = known.filter_map(|(name, says)| Some((name, says?)));
        Some(view! { <Facts items=known.collect() /> })
    };
    let again = Callback::new(move |()| project.again());
    view! {
        <article class="po-page">
            <header class="po-thing">
                <div>
                    <h1><bdi>{title}</bdi></h1>
                    <div class="po-thing-does">
                        <Show when=move || with_code.get()>
                            <Watch project=id /><Sync slug=slug on_done=again />
                        </Show>
                        {menu}
                    </div>
                </div>
                <div class="po-row-facts">{facts}</div>
            </header>
            <Show when=move || !description.read().trim().is_empty()>
                <section class="po-card po-said" aria-label=tr!("forms.field.description")><Prose text=description /></section>
            </Show>
            <PlansOf project=id />
            <ObjectivesOf project=id />
            <Releases project=id />
            <KnownSoFar slug=slug />
            {super::settings::administrator().then(||view!{<super::sharing::Policy slug=slug />})}
            <Section title=tr!("projects.detail.details")>{details}</Section>
        </article>
        {move || edits.get().map(|its| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { edits.set(None); project.again() });
            view! { <Write project=its open=open /> }
        })}
    }
}

/// What the details show of it.
struct WholeSeen {
    its: ProjectSeen,
    files: i64,
}

impl WholeSeen {
    fn of(it: ProjectWhole) -> Self {
        Self {
            its: it.project,
            files: it.file_count,
        }
    }
}

// ============================================================================
// Its code
// ============================================================================

/// Reads its code now.
#[component]
pub(super) fn Sync(
    slug: StoredValue<String>,
    on_done: Callback<()>,
    #[prop(optional)] directory_of: Option<Uuid>,
) -> impl IntoView {
    let notices = use_notices();
    let busy = RwSignal::new(false);
    let reads = move |_| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        let slug = slug.get_value();
        leptos::task::spawn_local(async move {
            let result = if let Some(project_id) = directory_of {
                // In Admin use the scoped directory command. An empty path
                // asks PO to resolve this project's current root on the server.
                let body = serde_json::json!({"project_id":project_id,"path":""});
                api::write::<Synced>(Method::POST, "/api/sync", &body).await
            } else {
                let path = format!("{}/sync", at(&slug));
                api::write::<Synced>(Method::POST, &path, &()).await
            };
            match result {
                Ok(Synced::Read(read)) => match read.skipped_reason {
                    Some(why) => notices.failed(why),
                    None => notices.done(tr!("projects.detail.codebaseSynced")),
                },
                Ok(Synced::GoesOn { .. }) => notices.done(tr!("projects.detail.syncGoesOn")),
                Err(why) => notices.failed(why.said()),
            }
            on_done.try_run(());
            busy.try_set(false);
        });
    };
    let says = move || match busy.get() {
        true => tr!("projects.detail.syncing"),
        false => tr!("projects.detail.sync"),
    };
    view! {
        <button type="button" class="vw-bouton vw-bouton--petit" disabled=busy title=tr!("projects.detail.syncAria") on:click=reads>
            {icon(lu::LuRefreshCw)}{says}
        </button>
    }
}

/// Whether its code is read again when it changes.
#[component]
pub(super) fn Watch(project: Uuid) -> impl IntoView {
    let notices = use_notices();
    let status = reading(|| async { api::get::<WatchStatus>("/api/watch").await });
    let busy = RwSignal::new(false);
    let is_on = Memo::new(move |_| {
        let status = status.ready();
        status.map(|it| {
            let mut watched = it.watched_projects.iter();
            watched.any(|it| it.project_id == project)
        })
    });
    let turns = move |_| {
        let Some(is_on) = is_on.get_untracked() else {
            return;
        };
        busy.set(true);
        let id = project.to_string();
        leptos::task::spawn_local(async move {
            let now = if is_on {
                let at = with_query("/api/watch", &[("project_id", Some(&*id))]);
                api::write::<WatchStatus>(Method::DELETE, &at, &()).await
            } else {
                let with = WatchRequest {
                    path: None,
                    project_id: Some(id),
                };
                api::write::<WatchStatus>(Method::POST, "/api/watch", &with).await
            };
            match now {
                Ok(now) => {
                    status.state.try_set(Answer::Ready(now));
                }
                Err(why) => notices.failed(why.said()),
            }
            busy.try_set(false);
        });
    };
    view! {
        <Show when=move || is_on.read().is_some()>
            <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit po-switch" role="switch" disabled=busy
                aria-checked=move || is_on.get().unwrap_or_default().to_string()
                title=move || if is_on.get() == Some(true) { tr!("ui.watcher.activeHint") } else { tr!("ui.watcher.inactiveHint") }
                on:click=turns>
                {move || if is_on.get() == Some(true) {
                    (icon(lu::LuEye), tr!("ui.watcher.on")).into_any()
                } else {
                    (icon(lu::LuEyeOff), tr!("ui.watcher.off")).into_any()
                }}
            </button>
        </Show>
    }
}

// ============================================================================
// Its releases
// ============================================================================

impl Known for ReleaseSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

fn release_at(id: Uuid) -> String {
    format!("/api/releases/{id}")
}

#[component]
fn Releases(project: Uuid) -> impl IntoView {
    let live = live::using();
    let of_project = format!("/api/projects/{project}/releases");
    let read = of_project.clone();
    let releases = reading(move || {
        live.follow(EntityType::Release);
        let at = with_query(&read, &[("limit", Some("100"))]);
        async move {
            let page: PageOf<ReleaseSeen> = api::get(&at).await?;
            Ok(page.items)
        }
    });
    let all = Signal::derive(move || releases.ready().unwrap_or_default());
    let writes = RwSignal::new(false);
    let again = Callback::new(move |()| releases.again());
    let row = move |it: ReleaseSeen| view! { <ReleaseRow it=it among=releases /> };
    view! {
        <Section title=tr!("projects.detail.releases") count=Signal::derive(move || releases.ready().map(|all| all.len()))
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("projects.detail.addRelease") on_press=move || writes.set(true) />
            })>
            <Show when=move || !all.read().is_empty() fallback=|| view! { <Nothing says=tr!("projects.detail.noReleases") /> }>
                <Rows label=tr!("projects.detail.releases")><Each of=all row=row /></Rows>
            </Show>
        </Section>
        <Show when=move || writes.get()><WriteRelease to=of_project.clone() open=writes on_done=again /></Show>
    }
}

#[component]
fn ReleaseRow(it: ReleaseSeen, among: Reading<Vec<ReleaseSeen>>) -> impl IntoView {
    let notices = use_notices();
    let id = it.id;
    let choose = Callback::new(move |status: ReleaseStatus| {
        among.amend(|all| {
            if let Some(it) = all.iter_mut().find(|it| it.id == id) {
                it.status = status.clone();
            }
        });
        let changed = UpdateReleaseRequest {
            status: Some(status),
            ..Default::default()
        };
        leptos::task::spawn_local(async move {
            match api::change(Method::PATCH, &release_at(id), Some(&changed)).await {
                Ok(()) => notices.done(tr!("tasks.toast.statusUpdated")),
                Err(why) => notices.failed(why.said()),
            }
            among.again();
        });
    });
    let remove = move || {
        let again = Callback::new(move |()| among.again());
        takes_away(
            notices,
            release_at(id),
            tr!("front.releases.deleted"),
            again,
        );
    };
    let actions = vec![
        Action::new(tr!("tasks.actions.delete"), lu::LuTrash2, remove).once_sure(
            tr!("front.releases.deleteTitle"),
            tr!("front.releases.deleteBody"),
        ),
    ];
    let title = match it.title.filter(|it| !it.trim().is_empty()) {
        Some(title) => format!("{} — {title}", it.version),
        None => it.version,
    };
    let (menu_of, over) = (title.clone(), it.status.is_over());
    let (due, out) = (it.target_date, it.released_at);
    view! {
        <Row title=title says=it.description.unwrap_or_default() over=Signal::stored(it.status == ReleaseStatus::Cancelled)
            leading=ViewFnOnce::from(|| icon(lu::LuTag))
            trailing=ViewFnOnce::from(move || out.map(|at| view! { <RelativeTime ms=at.timestamp_millis() /> }))
            facts=ViewFnOnce::from(move || view! {
                <StatusChoice status=Signal::stored(it.status) on_choice=choose />
                {due.filter(|_| out.is_none()).map(|due| view! { <Due at=due over=over /> })}
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

#[component]
fn WriteRelease(
    /// The address of those that it joins.
    #[prop(into)]
    to: String,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let new = || RwSignal::new(String::new());
    let (version, title, description, due) = (new(), new(), new(), new());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(version) = filled(version) else {
            return wrong.set(Some(tr!("forms.error.version")));
        };
        let new = CreateReleaseRequest {
            version,
            title: filled(title),
            description: filled(description),
            target_date: a_day(&due.read_untracked()),
        };
        sends(
            new,
            Method::POST,
            to.clone(),
            open,
            busy,
            wrong,
            move || {
                on_done.try_run(());
                notices.done(tr!("projects.detail.releaseAdded"));
            },
        );
    };
    view! {
        <Form title=tr!("projects.detail.addRelease") save=tr!("ui.create") open=open busy=busy on_save=save>
            <div class="po-form-pair">
                <Field label=tr!("forms.field.version") hint="1.0.0" value=version error=wrong autofocus=true />
                <Field label=tr!("forms.field.targetDate") kind="date" value=due />
            </div>
            <Field label=tr!("forms.field.title") hint=tr!("forms.placeholder.releaseTitle") value=title />
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.optionalDescription") value=description />
        </Form>
    }
}

// ============================================================================
// What is known of it
// ============================================================================

/// Project health and access to its graph.
#[component]
pub(super) fn KnownSoFar(slug: StoredValue<String>) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let known = reading(move || {
        live.follow(EntityType::Project);
        let at = format!("{}/intelligence/summary", at(&slug.read_value()));
        async move { api::get::<KnownOfIt>(&at).await }
    });
    let tile = |name: String, n: i64, says: String| {
        view! { <div><dt>{name}</dt><dd>{n}</dd><p>{says}</p></div> }
    };
    let all = move |it: KnownOfIt| {
        let KnownOfIt {
            code,
            knowledge,
            neural,
            skills,
        } = it;
        let calls = [
            (knowledge.stale_count > 0).then(|| {
                let term = tr!("intelDashboard.attention.staleTerm");
                tr!(
                    "intelDashboard.attention.stale",
                    count = knowledge.stale_count,
                    term = term
                )
            }),
            (neural.dead_notes_count > 0).then(|| {
                let term = tr!("intelDashboard.attention.deadTerm");
                tr!(
                    "intelDashboard.attention.dead",
                    count = neural.dead_notes_count,
                    term = term
                )
            }),
            (code.orphans > 0).then(|| {
                let term = tr!("intelDashboard.attention.orphansTerm");
                tr!(
                    "intelDashboard.attention.orphans",
                    count = code.orphans,
                    term = term
                )
            }),
        ];
        let calls = calls.into_iter().flatten();
        let calls = calls.map(|says| {
            view! {
                <li class=Tone::Warning.class()>{icon(Tone::Warning.icon())}<span>{says}</span></li>
            }
        });
        let calls = calls.collect_view();
        view! {
            <dl class="po-tiles">
                {(code.files > 0).then(|| tile(
                    tr!("intelDashboard.stats.codeEntities"),
                    code.files + code.functions,
                    tr!("intelDashboard.stats.codeEntitiesSub", files = code.files, functions = code.functions),
                ))}
                {tile(
                    tr!("intelDashboard.stats.notesDecisions"),
                    knowledge.notes + knowledge.decisions,
                    tr!("intelDashboard.stats.notesDecisionsSub", notes = knowledge.notes, decisions = knowledge.decisions),
                )}
                {tile(
                    tr!("intelDashboard.stats.skills"),
                    skills.total,
                    tr!("intelDashboard.stats.skillsSub", active = skills.active, emerging = skills.emerging),
                )}
                {tile(
                    tr!("intelDashboard.stats.synapses"),
                    neural.active_synapses,
                    tr!("intelDashboard.stats.synapsesSub", pct = percent(neural.avg_energy).trim_end_matches('%')),
                )}
            </dl>
            <ul class="po-calls">{calls}</ul>
        }
    };
    let body = move || match known.get() {
        Answer::Waiting => view! { <RowsToCome rows=1 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| known.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Answer::Ready(it) if it.knowledge.notes + it.knowledge.decisions + it.code.files == 0 => {
            view! { <Empty title=tr!("front.projects.nothingKnown") /> }.into_any()
        }
        Answer::Ready(it) => all(it).into_any(),
    };
    let layers = move || {
        let rest = format!("projects/{}/intelligence", encoded(&slug.read_value()));
        in_workspace(nav::standalone(), &here.slug.read(), &rest)
    };
    view! {
        <Section title=tr!("projects.common.health") action=ViewFnOnce::from(move || {
            view! {
                <a class="vw-bouton vw-bouton--fantome vw-bouton--petit" href=layers>
                    {icon(lu::LuBrain)}{tr!("front.projects.layers")}
                </a>
            }
        })>{body}</Section>
    }
}
