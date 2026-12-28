use gloo_net::http::Method;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::documents::{Document, DocumentFormat};
use po_contract::events::EntityType;
use uuid::Uuid;
use wasm_bindgen::JsCast;

use super::notes::page;
use super::proposals::OfProject;
use crate::address::{keep, settle};
use crate::api::{self, Asked, Failure, with_query};
use crate::live;
use crate::nav::Concept;
use crate::reading::{Known, Paged, Shape, paged};
use crate::shell::Here;
use crate::tr;
use crate::ui::{
    Action, Choice, Each, Empty, Explained, Fact, FilterBar, Form, More, Notices, Page,
    RelativeTime, Row, RowMenu, Rows, RowsToCome, Search, Select, Tone, TryAgain, icon, size,
    use_notices,
};

/// How many are read at once.
const AT_ONCE: usize = 50;

impl Known for Document {
    fn id(&self) -> Uuid {
        self.id
    }
}

fn at(id: Uuid) -> String {
    format!("/api/documents/{id}")
}

/// What a file is, for whoever sent it.
fn kind_of(document: &Document) -> (Icon, String) {
    let is_a_picture = document
        .mime_type
        .as_ref()
        .is_some_and(|it| it.starts_with("image/"));
    match document.format {
        DocumentFormat::Xlsx => (
            lu::LuFileSpreadsheet,
            tr!("siteOps.documents.kindSpreadsheet"),
        ),
        DocumentFormat::Pptx => (
            lu::LuPresentation,
            tr!("siteOps.documents.kindPresentation"),
        ),
        DocumentFormat::Pdf => (lu::LuFileText, "PDF".to_string()),
        DocumentFormat::Docx | DocumentFormat::PlainText => {
            (lu::LuFileText, tr!("siteOps.documents.kindDocument"))
        }
        DocumentFormat::Binary if is_a_picture => {
            (lu::LuFileImage, tr!("siteOps.documents.kindFile"))
        }
        DocumentFormat::Binary => (lu::LuFile, tr!("siteOps.documents.kindFile")),
    }
}

// ============================================================================
// Sending some
// ============================================================================

/// Why a file was not taken: each refusal asks something else of whoever sent it.
fn refused(name: &str, why: &Failure) -> String {
    let formats = || tr!("siteRest.upload.formats");
    let (status, says) = match why {
        Failure::Refused { status, why, .. } => (*status, why.trim()),
        Failure::Late => return tr!("siteRest.upload.timeout", name = name),
        Failure::Unreachable => return tr!("siteRest.upload.noConnection", name = name),
        Failure::Inconsistent | Failure::Unreadable { .. } => {
            return tr!("siteRest.upload.failed", name = name);
        }
    };
    match status {
        413 => tr!(
            "siteRest.upload.tooLarge",
            name = name,
            detail = tr!("siteRest.upload.sendSmaller")
        ),
        415 => tr!("siteRest.upload.noReader", name = name, formats = formats()),
        // « PDF support is not compiled in »: the file has no fault.
        501 => {
            let format = says.split_once(" support is not compiled in");
            let format = format.map_or(tr!("siteRest.upload.thisFormat"), |it| it.0.to_string());
            tr!(
                "siteRest.upload.notBuilt",
                name = name,
                format = format,
                formats = formats()
            )
        }
        422 => tr!(
            "siteRest.upload.unreadable",
            name = name,
            detail = tr!("siteRest.upload.emptyOrDamaged")
        ),
        401 | 403 => tr!("siteRest.upload.forbidden", name = name),
        _ if says.is_empty() => tr!("siteRest.upload.failed", name = name),
        _ => tr!(
            "siteRest.upload.failedWithDetail",
            name = name,
            detail = says
        ),
    }
}

/// What to say of one that was taken, but that no search will find.
fn but(document: &Document) -> Option<String> {
    let name = &document.filename;
    if !document.extracted {
        return Some(tr!("siteRest.upload.stored.noText", name = name));
    }
    if document.chunk_count == 0 {
        return Some(tr!("siteRest.upload.stored.noChunks", name = name));
    }
    let first = document.warnings.first();
    first.map(|says| format!("{name} — {says}"))
}

async fn send(file: &web_sys::File, project: &str) -> Asked<Document> {
    let form = web_sys::FormData::new().map_err(|_| Failure::Unreachable)?;
    let _ = form.append_with_str("project_id", project);
    let _ = form.append_with_blob_and_filename("file", file, &file.name());
    api::send_file("/api/documents", form).await
}

/// How many of those that were chosen are sent.
type Sending = RwSignal<Option<(usize, usize)>>;

/// One after the other: a file that is refused does not hold the next ones.
fn send_all(
    notices: Notices,
    files: Vec<web_sys::File>,
    project: String,
    sending: Sending,
    then: impl FnOnce() + 'static,
) {
    leptos::task::spawn_local(async move {
        let (total, mut taken) = (files.len(), 0);
        for (n, file) in files.iter().enumerate() {
            sending.try_set(Some((n + 1, total)));
            match send(file, &project).await {
                Ok(document) => {
                    taken += 1;
                    if let Some(but) = but(&document) {
                        notices.but(but);
                    }
                }
                Err(why) => notices.failed(refused(&file.name(), &why)),
            }
        }
        sending.try_set(None);
        match taken {
            0 => return,
            1 => notices.done(tr!("siteOps.documents.added")),
            n => notices.done(tr!("siteOps.documents.addedMany", count = n)),
        }
        then();
    });
}

/// The browser saves it, under its name.
fn save(notices: Notices, document: &Document) {
    let (at, name) = (
        format!("{}/raw", at(document.id)),
        document.filename.clone(),
    );
    leptos::task::spawn_local(async move {
        let saved = async {
            let bytes = api::file(&at).await?;
            let held = web_sys::Url::create_object_url_with_blob(&bytes);
            let held = held.map_err(|_| Failure::Unreachable)?;
            let link = leptos::prelude::document().create_element("a");
            let link = link.map(|it| it.unchecked_into::<web_sys::HtmlAnchorElement>());
            if let Ok(link) = link {
                link.set_href(&held);
                link.set_download(&name);
                link.click();
            }
            // The browser has to have begun to read it.
            let let_go = move || {
                let _ = web_sys::Url::revoke_object_url(&held);
            };
            gloo_timers::callback::Timeout::new(60_000, let_go).forget();
            Ok(())
        };
        let saved: Asked<()> = saved.await;
        if let Err(why) = saved {
            notices.failed(format!("{name} — {}", why.said()));
        }
    });
}

// ============================================================================
// The list
// ============================================================================

#[component]
pub fn Documents() -> impl IntoView {
    let (here, live, notices) = (Here::using(), live::using(), use_notices());
    let asked = use_query_map().get_untracked();
    let kept = |name: &str| RwSignal::new(asked.get(name).unwrap_or_default());
    let (typed, project) = (kept("q"), kept("project"));
    let looked_for = RwSignal::new(typed.get_untracked());
    settle(typed, looked_for);
    keep([("q", looked_for), ("project", project)]);

    let documents = paged(AT_ONCE, move || {
        live.follow(EntityType::Document);
        let (slug, project, words) = (here.slug.get(), project.get(), looked_for.get());
        move |offset: usize, limit: usize| {
            let (offset, limit) = (offset.to_string(), limit.to_string());
            let kept = |value: &str| Some(value.trim().to_string()).filter(|it| !it.is_empty());
            let (project, words) = (kept(&project), kept(&words));
            let query = [
                ("workspace_slug", Some(&*slug)),
                ("project_id", project.as_deref()),
                ("search", words.as_deref()),
                ("offset", Some(&*offset)),
                ("limit", Some(&*limit)),
            ];
            let at = with_query("/api/documents", &query);
            async move { page(&at).await }
        }
    });

    // A file goes with a project: the one that is looked at, the only one there is, or the one that one says.
    let projects = Memo::new(move |_| {
        let known = here.projects.ready().unwrap_or_default().into_iter();
        known.map(|it| (it.id, it.name)).collect::<Vec<_>>()
    });
    let goes_with = Memo::new(move |_| match (&**project.read(), &**projects.read()) {
        ("", [(only, _)]) => Some(only.to_string()),
        ("", _) => None,
        (chosen, _) => Some(chosen.to_string()),
    });
    let (sending, asks) = (RwSignal::new(None), RwSignal::new(false));
    let into = RwSignal::new(String::new());
    let field = NodeRef::<html::Input>::new();
    let choose_files = move |project: String| {
        into.set(project);
        if let Some(field) = field.get_untracked() {
            field.click();
        }
    };
    let begin = move || match goes_with.get_untracked() {
        Some(project) => choose_files(project),
        None => {
            let first = projects.read_untracked();
            into.set(first.first().map(|it| it.0.to_string()).unwrap_or_default());
            asks.set(true);
        }
    };
    let chosen = move |_| {
        let Some(field) = field.get_untracked() else {
            return;
        };
        let files = field.files().map(|files| {
            let files = (0..files.length()).filter_map(|n| files.get(n));
            files.collect::<Vec<_>>()
        });
        // The same file can be chosen again.
        field.set_value("");
        if let Some(files) = files.filter(|files| !files.is_empty()) {
            let project = into.get_untracked();
            send_all(notices, files, project, sending, move || documents.again());
        }
    };
    let says = move || match sending.get() {
        None => tr!("siteOps.documents.upload"),
        Some((_, 1)) => tr!("siteOps.documents.uploading"),
        Some((n, total)) => tr!("siteOps.documents.uploadingOf", current = n, total = total),
    };
    let button = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--primaire" aria-busy=move || sending.read().is_some().then_some("true")
                disabled=move || sending.read().is_some() || projects.read().is_empty() on:click=move |_| begin()>
                {icon(lu::LuUpload)}{says}
            </button>
        }
    };

    let on = Signal::derive(move || {
        let project = here.project_named(&project.read());
        project.into_iter().collect::<Vec<_>>()
    });
    let clear = Callback::new(move |()| project.set(String::new()));
    let everything_again = move |_| {
        clear.run(());
        typed.set(String::new());
    };
    let looks =
        Memo::new(move |_| !looked_for.read().trim().is_empty() || !project.read().is_empty());
    let shape = Memo::new(move |_| {
        documents
            .state
            .with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    });
    let items = Signal::derive(move || {
        let known = documents.state.get();
        match known {
            crate::reading::Answer::Ready(pages) => pages.items,
            _ => Vec::new(),
        }
    });
    let has_more = Memo::new(move |_| items.read().len() < documents.total().unwrap_or_default());
    let row =
        move |document: Document| view! { <DocumentRow document=document documents=documents /> };
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=5 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| documents.again());
            view! { <TryAgain title=tr!("siteOps.documents.loadFailed") why=why again=again /> }.into_any()
        }
        Shape::Nothing if looks.get() => view! {
            <Empty title=tr!("siteOps.documents.noMatchTitle") says=tr!("siteOps.documents.noMatchDescription")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=everything_again>{tr!("siteOps.documents.clear")}</button>
                }) />
        }
        .into_any(),
        Shape::Nothing => {
            let formats = tr!("siteRest.upload.formats");
            view! {
                <Empty title=tr!("siteOps.documents.emptyTitle") says=tr!("siteOps.documents.emptyUpload", formats = formats)
                    action=ViewFnOnce::from(button) />
            }
            .into_any()
        }
        Shape::Something => view! {
            <Rows label=tr!("siteOps.documents.listLabel")><Each of=items row=row /></Rows>
            <Show when=move || has_more.get()><More list=documents /></Show>
        }
        .into_any(),
    }
    };
    let count = Signal::derive(move || documents.total());
    let several = Memo::new(move |_| projects.read().len() > 1);
    let hint = || tr!("siteOps.documents.searchPlaceholder");
    let choices = Signal::derive(move || {
        let known = projects.get().into_iter();
        known
            .map(|(id, name)| Choice::new(id.to_string(), name))
            .collect::<Vec<_>>()
    });
    view! {
        <Page title=Concept::Documents.name() says=tr!("nomenclature.documents.description") count=count
            action=ViewFnOnce::from(button)
            under=ViewFnOnce::from(move || view! {
                <Explained key="documents" what=tr!("nomenclature.documents.what") why=tr!("nomenclature.documents.why")
                    different=tr!("nomenclature.documents.different") />
                <Show when=move || several.get()
                    fallback=move || view! { <div class="po-filters"><Search words=typed hint=hint() /></div> }>
                    <FilterBar words=typed hint=hint() on=on on_clear=clear><OfProject value=project /></FilterBar>
                </Show>
            })>
            <input node_ref=field type="file" multiple hidden aria-label=tr!("siteOps.documents.chooseFiles") on:change=chosen />
            {list}
        </Page>
        <Show when=move || asks.get()>
            <Form title=tr!("siteOps.documents.upload") save=tr!("siteOps.documents.chooseFiles") open=asks busy=RwSignal::new(false)
                on_save=move || {
                    asks.set(false);
                    choose_files(into.get_untracked());
                }>
                <Select label=tr!("forms.field.project") choices=choices value=into titled=true />
            </Form>
        </Show>
    }
}

#[component]
fn DocumentRow(document: Document, documents: Paged<Document>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = document.id;
    let delete = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    documents.again();
                    notices.done(tr!("siteOps.documents.deleted"));
                }
                Err(why) => {
                    let failed = tr!("siteOps.documents.deleteFailed");
                    notices.failed(format!("{failed} — {}", why.said()));
                }
            }
        });
    };
    let name = document.filename.clone();
    let open = {
        let document = document.clone();
        move || save(notices, &document)
    };
    let actions = vec![
        Action::new(tr!("front.documents.download"), lu::LuDownload, open),
        Action::new(tr!("siteOps.documents.delete"), lu::LuTrash2, delete).once_sure(
            tr!("siteOps.documents.deleteTitle"),
            tr!("siteOps.documents.deleteDescription", name = name),
        ),
    ];
    let (drawing, kind) = kind_of(&document);
    let pages = match document.page_count {
        0 => None,
        1 => Some(tr!("siteOps.documents.pageOne")),
        n => Some(tr!("siteOps.documents.pageOther", count = n)),
    };
    let its_project = move || {
        let named = here.project_named(&document.project_id?.to_string())?;
        Some(view! {
            <Fact drawing=Concept::Projects.icon() title=tr!("siteOps.documents.projectLabel") says=named />
        })
    };
    let when = document.created_at.timestamp_millis();
    let (menu_of, unread) = (name.clone(), !document.extracted);
    view! {
        <Row title=name leading=ViewFnOnce::from(move || icon(drawing))
            trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
            facts=ViewFnOnce::from(move || view! {
                {unread.then(|| view! {
                    <span class=format!("po-status {}", Tone::Muted.class())>
                        {icon(Tone::Muted.icon())}{tr!("siteOps.documents.notReadable")}
                    </span>
                })}
                <Fact title=tr!("siteOps.documents.typeLabel") says=kind />
                {pages.map(|says| view! { <Fact says=says /> })}
                <Fact says=size(document.size_bytes) />
                {its_project}
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}
