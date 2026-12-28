//! Skills in the workspace, including the ones shared by all projects.

use std::collections::HashSet;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::{html, prelude::*};
use po_contract::events::EntityType;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uuid::Uuid;
use wasm_bindgen_futures::JsFuture;

use crate::pages::parts::Nothing;
use crate::reading::{Answer, reading};
use crate::shell::{Here, all_of};
use crate::ui::{
    Action, Choice, Each, Fact, Field, Form, Page, Row, RowMenu, Rows, RowsToCome, Select,
    TextArea, TryAgain, icon, use_notices,
};
use crate::{api, live, tr, trn};
use po_contract::workspaces::ProjectSeen;

#[path = "registry.rs"]
mod registry;

const SKILLS: &str = "/api/skills";
const IMPORT: &str = "/api/skills/import";

fn at(id: Uuid) -> String {
    format!("{SKILLS}/{id}")
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
struct Skill {
    id: Uuid,
    project_id: Option<Uuid>,
    name: String,
    description: String,
    tags: Vec<String>,
    status: String,
    context_template: Option<String>,
}

fn status_label(status: &str) -> String {
    match status {
        "emerging" => tr!("front.skillsForm.status.emerging"),
        "active" => tr!("ui.status.active"),
        "dormant" => tr!("front.skillsForm.status.dormant"),
        "imported" => tr!("front.skillsForm.status.imported"),
        "archived" => tr!("ui.status.archived"),
        other => other.into(),
    }
}

// SkillStatus::can_transition_to permits a no-op, even for an archived skill.
fn choices_from(status: &str) -> &'static [&'static str] {
    match status {
        "emerging" => &["emerging", "active", "dormant", "archived"],
        "active" => &["active", "dormant", "archived"],
        "dormant" => &["dormant", "active", "archived"],
        "imported" => &["imported", "active", "archived"],
        "archived" => &["archived"],
        _ => &[],
    }
}

#[derive(Clone)]
enum Edit {
    Write(Option<Skill>),
    Import,
    Publish(Skill),
    Registry,
}

#[derive(Clone, Debug, PartialEq)]
struct Query {
    workspace: String,
    projects: Vec<Uuid>,
    revision: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Batch {
    rows: Vec<Skill>,
    error: Option<api::Failure>,
}

impl Batch {
    fn append(&mut self, project: Uuid, seen: &mut HashSet<Uuid>, result: api::Asked<Vec<Skill>>) {
        match result {
            Ok(items) => self.rows.extend(
                items
                    .into_iter()
                    .filter(|s| s.project_id.is_none_or(|id| id == project) && seen.insert(s.id)),
            ),
            Err(why) => self.error = Some(why),
        }
    }
}

// Reading normally keeps the last successful answer during a refresh.
// Never retain a row from another scope, or one from a failed project.
fn current(query: &Query, answer: Answer<(Query, Batch)>) -> Answer<Batch> {
    match answer {
        Answer::Ready((for_query, items)) if query == &for_query => Answer::Ready(items),
        Answer::Failed(why) => Answer::Failed(why),
        _ => Answer::Waiting,
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Submission {
    Ready,
    Sending,
    Uncertain(Uuid),
}

impl Submission {
    fn after_error(project: Option<Uuid>, why: &api::Failure) -> Self {
        match (project, why) {
            (
                Some(_),
                api::Failure::Refused {
                    status: 400..=407 | 409..=499,
                    ..
                },
            ) => Self::Ready,
            (Some(id), _) => Self::Uncertain(id),
            (None, _) => Self::Ready,
        }
    }

    fn may_acknowledge(self, query: &Query, answer: &Answer<Batch>) -> bool {
        matches!(self, Self::Uncertain(id) if query.projects == [id])
            && matches!(answer, Answer::Ready(batch) if batch.error.is_none())
    }
}

#[derive(Clone, Copy)]
struct Writes {
    submission: RwSignal<Submission>,
    valid: Memo<bool>,
    reload: Callback<Option<Uuid>>,
}

#[component]
pub fn Skills() -> impl IntoView {
    let here = Here::using();
    let live = live::using();
    let project = RwSignal::new(String::new());
    let revision = RwSignal::new(0_u64);
    // The shell retains its previous project list during navigation. Bind our
    // destinations to the slug whose request actually returned them.
    let loaded = reading(move || {
        live.follow(EntityType::Project);
        live.follow(EntityType::Workspace);
        let slug = here.slug.get();
        let at = format!("/api/workspaces/{}/projects", api::encoded(&slug));
        async move { Ok((slug, api::get::<Vec<ProjectSeen>>(&at).await)) }
    });
    let available = Memo::new(move |_| match loaded.get() {
        Answer::Ready((slug, result)) if slug == here.slug.get() => match result {
            Ok(rows) => Answer::Ready(rows),
            Err(why) => Answer::Failed(why),
        },
        _ => Answer::Waiting,
    });
    let projects = Signal::derive(move || {
        available.with(|a| match a {
            Answer::Ready(all) => all
                .iter()
                .map(|p| Choice::new(p.id.to_string(), p.name.clone()))
                .collect::<Vec<_>>(),
            _ => Vec::new(),
        })
    });
    let filters = Signal::derive(move || {
        let mut options = vec![Choice::new("", tr!("siteKnowledge.shared.allProjects"))];
        options.extend(projects.get());
        options
    });
    let named = move |id: Uuid| {
        let id = id.to_string();
        projects
            .read()
            .iter()
            .find(|p| p.value == id)
            .map(|p| p.label.clone())
            .unwrap_or(id)
    };
    let query = Memo::new(move |_| {
        let selected = project.get();
        let projects = available.with(|a| match a {
            Answer::Ready(all) => all
                .iter()
                .filter(|p| selected.is_empty() || selected == p.id.to_string())
                .map(|p| p.id)
                .collect(),
            _ => Vec::new(),
        });
        Query {
            workspace: here.slug.get(),
            projects,
            revision: revision.get(),
        }
    });
    Effect::new(move |_| {
        if !project.read().is_empty()
            && query.read().projects.is_empty()
            && matches!(available.get(), Answer::Ready(_))
        {
            project.set(String::new());
        }
    });
    let skills = reading(move || {
        live.follow(EntityType::Skill);
        let query = query.get();
        async move {
            let mut batch = Batch::default();
            let mut seen = HashSet::new();
            for &id in &query.projects {
                let p = id.to_string();
                let result = all_of::<Skill>(SKILLS, &[("project_id", Some(&p))]).await;
                batch.append(id, &mut seen, result);
            }
            Ok((query, batch))
        }
    });
    let shown = Memo::new(move |_| current(&query.read(), skills.get()));
    let edit = RwSignal::new(None::<(Query, Edit)>);
    let choose = move |what| edit.set(Some((query.get_untracked(), what)));
    let items = Signal::derive(move || {
        shown.with(|a| match a {
            Answer::Ready(batch) => batch.rows.clone(),
            _ => Vec::new(),
        })
    });
    let count = Signal::derive(move || {
        shown.with(|a| match a {
            Answer::Ready(batch) if batch.error.is_none() => Some(batch.rows.len()),
            _ => None,
        })
    });
    let valid = Memo::new(move |_| {
        edit.with(|it| match it {
            Some((opened, what)) if opened == &*query.read() => match what {
                Edit::Write(Some(it)) | Edit::Publish(it) => items.read().contains(it),
                _ => !opened.projects.is_empty(),
            },
            _ => false,
        })
    });
    Effect::new(move |_| {
        if edit.read().is_some() && !valid.get() {
            edit.set(None);
        }
    });
    let submission = RwSignal::new(Submission::Ready);
    // Keep ownership on the page even when the user closes a busy dialog.
    let reload = Callback::new(move |destination: Option<Uuid>| {
        if let Some(id) = destination {
            project.set(id.to_string());
        }
        revision.update(|v| *v += 1);
    });
    let writes = Writes {
        submission,
        valid,
        reload,
    };
    let receipt = RwSignal::new(None::<(String, Uuid)>);
    let latest = Memo::new(move |_| {
        receipt
            .get()
            .and_then(|(slug, id)| (slug == here.slug.get()).then_some(id))
    });
    let row = move |it: Skill| {
        let copy = it.clone();
        let change = Action::new(tr!("projects.common.edit"), lu::LuPencil, move || {
            if submission.get_untracked() == Submission::Ready {
                choose(Edit::Write(Some(copy.clone())));
            }
        });
        let name = it.name.clone();
        let mut actions = vec![change];
        if it.project_id.is_some() {
            let source = it.clone();
            actions.push(Action::new(
                tr!("front.registry.publish"),
                lu::LuShare2,
                move || {
                    if submission.get_untracked() == Submission::Ready {
                        choose(Edit::Publish(source.clone()));
                    }
                },
            ));
        }
        let status = status_label(&it.status);
        let owner = match it.project_id {
            Some(id) => named(id),
            None => tr!("front.skillsForm.common.global"),
        };
        let tags = it.tags.join(", ");
        view! {
            <Row title=it.name says=it.description
                facts=ViewFnOnce::from(move || view! {
                    <Fact says=owner /><Fact says=status />
                    {(!tags.is_empty()).then(|| view! { <Fact says=tags /> })}
                })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=name actions=actions /> }) />
        }
    };
    let again = Callback::new(move |()| {
        if matches!(available.get(), Answer::Failed(_)) {
            loaded.again();
        }
        skills.again();
    });
    let list = move || match (available.get(), shown.get()) {
        (Answer::Failed(why), _) | (_, Answer::Failed(why)) => view! {
            <TryAgain title=tr!("front.skillsForm.skillDetail.loadFailed") why=why again=again />
        }
        .into_any(),
        (Answer::Waiting, _) | (_, Answer::Waiting) => view! { <RowsToCome /> }.into_any(),
        (Answer::Ready(all), _) if all.is_empty() => view! {
            <Nothing says=tr!("front.skillsForm.skills.noProjectsHint") />
        }
        .into_any(),
        (_, Answer::Ready(batch)) => {
            let empty = batch.rows.is_empty() && batch.error.is_none();
            view! {
                {batch.error.map(|why| view! {
                    <TryAgain title=tr!("front.skillsForm.skillDetail.loadFailed") why=why again=again />
                })}
                {empty.then(|| view! { <Nothing says=tr!("front.skillsForm.skills.empty.title") /> })}
                <Rows label=tr!("nav.concepts.skills")><Each of=items row=row /></Rows>
            }.into_any()
        }
    };
    let acknowledge = move || {
        submission
            .get()
            .may_acknowledge(&query.read(), &shown.read())
    };
    let uncertain = move || {
        let Submission::Uncertain(id) = submission.get() else {
            return None;
        };
        let project_name = named(id);
        Some(view! {
            <p role="alert">{tr!("front.skillsForm.uncertain", project=project_name)}</p>
            <button type="button" class="vw-bouton" disabled=move || !acknowledge()
                on:click=move |_| { if acknowledge() { submission.set(Submission::Ready); } }>
                {tr!("front.skillsForm.checked")}
            </button>
        })
    };
    let editor = move || {
        edit.get().map(|(scope, what)| {
            let open = RwSignal::new(true);
            Effect::new(move |_| {
                if !open.get() {
                    edit.set(None);
                }
            });
            let active = project.get_untracked();
            let target = projects.get_untracked();
            let first = target
                .iter()
                .position(|p| p.value == active)
                .unwrap_or_default();
            let into = RwSignal::new(
                target
                    .get(first)
                    .map(|p| p.value.clone())
                    .unwrap_or_default(),
            );
            match what {
                Edit::Write(initial) => view! {
                    <WriteSkill initial=initial open=open projects=projects into=into writes=writes />
                }.into_any(),
                Edit::Import => view! {
                    <ImportSkill open=open projects=projects into=into writes=writes />
                }.into_any(),
                Edit::Publish(source) => view! {
                    <registry::Publish open=open source=source projects=projects writes=writes
                        receipt=receipt workspace=scope.workspace />
                }.into_any(),
                Edit::Registry => view! {
                    <registry::FromRegistry open=open projects=projects writes=writes recent=latest.get_untracked() />
                }.into_any(),
            }
        })
    };
    let none = move || query.read().projects.is_empty() || submission.get() != Submission::Ready;
    view! {
        <Page title=tr!("nav.concepts.skills") says=tr!("front.skillsForm.skills.description") count=count
            action=ViewFnOnce::from(move || view! {
                <div class="po-filters-line">
                    <button type="button" class="vw-bouton" disabled=none on:click=move |_| choose(Edit::Registry)>
                        {icon(lu::LuBookOpen)}{tr!("front.registry.local")}
                    </button>
                    <button type="button" class="vw-bouton" disabled=none on:click=move |_| choose(Edit::Import)>
                        {icon(lu::LuUpload)}{tr!("front.skillsForm.common.import")}
                    </button>
                    <button type="button" class="vw-bouton vw-bouton--primaire" disabled=none
                        on:click=move |_| choose(Edit::Write(None))>
                        {icon(lu::LuPlus)}{tr!("front.skillsForm.skills.newSkill")}
                    </button>
                </div>
            })
            under=ViewFnOnce::from(move || view! {
                <Show when=move || projects.read().len().gt(&1)>
                    <Select label=tr!("siteKnowledge.shared.allProjects") choices=filters value=project />
                </Show>
            })>
            {uncertain}
            {move || latest.get().map(|id| view! {
                <p class="po-hint">{tr!("front.registry.id")}" "<code>{id.to_string()}</code></p>
            })}
            {list}
        </Page>
        {editor}
    }
}

// Empty description and tags are absent on POST. On PUT, only changed fields
// travel, including "" and [] to clear them. In particular never send project_id
// on edit: its JSON null value would promote a local skill to a global one.
fn skill_body(
    initial: Option<&Skill>,
    project: Uuid,
    name: &str,
    description: &str,
    tags: &str,
    status: &str,
    template: &str,
) -> Value {
    let mut body = json!({});
    if initial.is_none() {
        body["project_id"] = json!(project);
    }
    if initial.is_none_or(|s| s.name != name) {
        body["name"] = json!(name.trim());
    }
    if initial.map_or(!description.trim().is_empty(), |s| {
        s.description != description
    }) {
        body["description"] = json!(description.trim());
    }
    if initial.is_none_or(|s| s.tags.join(", ") != tags) {
        let tags = tags
            .split(',')
            .map(str::trim)
            .filter(|tag| !tag.is_empty())
            .collect::<Vec<_>>();
        if initial.is_some() || !tags.is_empty() {
            body["tags"] = json!(tags);
        }
    }
    if let Some(it) = initial {
        if it.status != status {
            body["status"] = json!(status);
        }
        if it.context_template.as_deref().unwrap_or_default() != template {
            body["context_template"] = json!(template);
        }
    }
    body
}

#[derive(Deserialize)]
struct Imported {
    skill_id: Uuid,
    notes_created: usize,
    decisions_imported: usize,
}

// An import returns a receipt, whereas create and update return the skill.
async fn write(method: Method, to: &str, body: &Value) -> api::Asked<(Uuid, String)> {
    if to.ends_with("/import") {
        let it: Imported = api::write(method, to, body).await?;
        let said = tr!(
            "front.skillsForm.skills.imported",
            notes = it.notes_created,
            decisions = it.decisions_imported
        );
        Ok((it.skill_id, said))
    } else {
        let it: Skill = api::write(method, to, body).await?;
        let said = if to == SKILLS {
            tr!("front.skillsForm.skills.created")
        } else {
            tr!("front.skillsForm.updated")
        };
        Ok((it.id, said))
    }
}

#[derive(Clone, Copy)]
struct Saving {
    open: RwSignal<bool>,
    busy: RwSignal<bool>,
    error: RwSignal<Option<String>>,
    writes: Writes,
    notices: crate::ui::Notices,
}

impl Saving {
    fn new(open: RwSignal<bool>, writes: Writes) -> Self {
        Self {
            open,
            busy: RwSignal::new(false),
            error: RwSignal::new(None),
            writes,
            notices: use_notices(),
        }
    }

    fn begin(self) -> bool {
        let submission = self.writes.submission;
        if !self.writes.valid.get_untracked() || submission.get_untracked() != Submission::Ready {
            return false;
        }
        submission.set(Submission::Sending);
        self.busy.set(true);
        self.error.set(None);
        true
    }

    fn send(self, method: Method, to: String, body: Value, project: Option<Uuid>) {
        if !self.begin() {
            return;
        }
        let submission = self.writes.submission;
        leptos::task::spawn_local(async move {
            match write(method, &to, &body).await {
                Err(why) => {
                    let state = Submission::after_error(project, &why);
                    submission.try_set(state);
                    if state != Submission::Ready {
                        self.writes.reload.try_run(project);
                        self.open.try_set(false);
                        return;
                    }
                    self.busy.try_set(false);
                    // Avoid echoing rejected file content in an import error.
                    let message = match &why {
                        api::Failure::Refused { status: 409, .. }
                            if to.starts_with("/api/registry/") =>
                        {
                            tr!("front.registry.conflict")
                        }
                        api::Failure::Refused { status, .. } if to.ends_with("/import") => {
                            format!("{} (HTTP {status})", tr!("front.skillsForm.import.failed"))
                        }
                        _ => why.said(),
                    };
                    self.error.try_set(Some(message));
                }
                Ok((id, message)) => {
                    submission.try_set(Submission::Ready);
                    // A failed read must never cause a successful import to be retried.
                    self.writes.reload.try_run(project);
                    self.open.try_set(false);
                    match api::get::<Skill>(&at(id)).await {
                        Ok(it)
                            if it.id == id && project.is_none_or(|p| it.project_id == Some(p)) =>
                        {
                            self.notices.done(message)
                        }
                        Ok(_) => self
                            .notices
                            .but(tr!("front.skillsForm.skillDetail.loadFailed")),
                        Err(why) => self.notices.but(why.said()),
                    }
                }
            }
        });
    }
}

#[component]
fn WriteSkill(
    initial: Option<Skill>,
    open: RwSignal<bool>,
    projects: Signal<Vec<Choice>>,
    into: RwSignal<String>,
    writes: Writes,
) -> impl IntoView {
    let saving = Saving::new(open, writes);
    let known = initial.as_ref();
    let name = RwSignal::new(known.map(|s| s.name.clone()).unwrap_or_default());
    let description = RwSignal::new(known.map(|s| s.description.clone()).unwrap_or_default());
    let tags = RwSignal::new(known.map(|s| s.tags.join(", ")).unwrap_or_default());
    let status = RwSignal::new(known.map(|s| s.status.clone()).unwrap_or_default());
    let template = RwSignal::new(
        known
            .and_then(|s| s.context_template.clone())
            .unwrap_or_default(),
    );
    let lifecycle = known.map(|it| {
        let choices = choices_from(&it.status).iter()
            .map(|&s| Choice::new(s, status_label(s))).collect::<Vec<_>>();
        view! {
            <Select label=tr!("planDetail.details.status") choices=choices value=status titled=true />
            <TextArea label=tr!("front.skillsForm.skillDetail.template.title") value=template />
        }
    });
    let creating = initial.is_none();
    let (title, save) = if creating {
        (tr!("front.skillsForm.skills.createTitle"), tr!("ui.create"))
    } else {
        (tr!("projects.common.edit"), tr!("siteKnowledge.note.save"))
    };
    let submit = move || {
        if name.read_untracked().trim().is_empty() {
            return saving.error.set(Some(tr!("forms.error.name")));
        }
        let project = Uuid::parse_str(&into.read_untracked()).ok();
        if creating
            && (project.is_none()
                || !projects
                    .read_untracked()
                    .iter()
                    .any(|p| p.value == *into.read_untracked()))
        {
            return saving
                .error
                .set(Some(tr!("front.skillsForm.error.project")));
        }
        let body = skill_body(
            initial.as_ref(),
            project.unwrap_or_default(),
            &name.read_untracked(),
            &description.read_untracked(),
            &tags.read_untracked(),
            &status.read_untracked(),
            &template.read_untracked(),
        );
        if body == json!({}) {
            return open.set(false);
        }
        match &initial {
            None => saving.send(Method::POST, SKILLS.into(), body, project),
            Some(it) => saving.send(Method::PUT, at(it.id), body, None),
        }
    };
    view! {
        <Form title=title save=save open=open busy=saving.busy on_save=submit>
            {creating.then(|| view! { <Select label=tr!("forms.field.project") choices=projects value=into titled=true /> })}
            <Field label=tr!("forms.field.name") value=name error=saving.error autofocus=true />
            <TextArea label=tr!("forms.field.description") value=description />
            <Field label=tr!("forms.field.tags") hint=tr!("forms.placeholder.tags") value=tags />
            {lifecycle}
        </Form>
    }
}

#[derive(Debug, PartialEq)]
enum FileError {
    Extension,
    Json,
    Package,
    MissingExport,
}

fn package(name: &str, content: &str) -> Result<Value, FileError> {
    if !name.ends_with(".json") {
        return Err(FileError::Extension);
    }
    let data: Value = serde_json::from_str(content).map_err(|_| FileError::Json)?;
    validate_package(&data)?;
    Ok(data)
}

fn validate_package(data: &Value) -> Result<(), FileError> {
    if !matches!(data["schema_version"].as_u64(), Some(1..=3))
        || !data["metadata"].is_object()
        || !data["skill"]["name"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty())
        || !data["notes"].is_array()
        || !data["decisions"].is_array()
    {
        return Err(FileError::Package);
    }
    // Only the server authenticates this signature. Never strip or rewrite it.
    if !["source_did", "signature_hex", "content_hash", "signed_at"]
        .iter()
        .all(|key| {
            data["signature"][*key]
                .as_str()
                .is_some_and(|it| !it.trim().is_empty())
        })
        || data["notes"].as_array().is_none_or(Vec::is_empty)
    {
        return Err(FileError::MissingExport);
    }
    Ok(())
}

fn import_body(project: Uuid, package: Value, strategy: &str) -> Value {
    // Preserve the complete export, including protocols and any new metadata.
    json!({"project_id":project, "package":package, "conflict_strategy":strategy})
}

fn preview(data: &Value) -> String {
    let count = |key: &str| data[key].as_array().map_or(0, Vec::len);
    let skill = &data["skill"];
    let mut parts = vec![
        skill["name"].as_str().unwrap_or_default().into(),
        trn!(
            "front.skillsForm.import.note.one",
            "front.skillsForm.import.note.other",
            count("notes")
        ),
        trn!(
            "front.skillsForm.import.decision.one",
            "front.skillsForm.import.decision.other",
            count("decisions")
        ),
    ];
    if count("protocols") > 0 {
        parts.push(trn!(
            "front.skillsForm.import.protocol.one",
            "front.skillsForm.import.protocol.other",
            count("protocols")
        ));
    }
    if let Some(project) = data["metadata"]["source_project"].as_str() {
        parts.push(tr!("front.skillsForm.import.from", project = project));
    }
    if let Some(description) = skill["description"].as_str().filter(|s| !s.is_empty()) {
        parts.push(description.into());
    }
    if let Some(tags) = skill["tags"].as_array() {
        parts.extend(
            tags.iter()
                .filter_map(Value::as_str)
                .map(|t| format!("#{t}")),
        );
    }
    parts.join(" · ")
}

#[component]
fn ImportSkill(
    open: RwSignal<bool>,
    projects: Signal<Vec<Choice>>,
    into: RwSignal<String>,
    writes: Writes,
) -> impl IntoView {
    let saving = Saving::new(open, writes);
    let choices = vec![
        Choice::new("skip", tr!("front.skillsForm.import.conflictSkip")),
        Choice::new("merge", tr!("front.skillsForm.import.conflictMerge")),
        Choice::new("replace", tr!("front.skillsForm.import.conflictReplace")),
    ];
    let strategy = RwSignal::new("skip".to_string());
    let parsed = RwSignal::new(None::<Value>);
    let file_name = RwSignal::new(String::new());
    let reviewed = RwSignal::new(false);
    let show_data = RwSignal::new(false);
    Effect::new(move |_| {
        into.track();
        strategy.track();
        reviewed.set(false);
    });
    let generation = RwSignal::new(0_u64);
    let field = NodeRef::<html::Input>::new();
    let read = move |file: web_sys::File| {
        let n = generation.get_untracked() + 1;
        generation.set(n);
        parsed.set(None);
        reviewed.set(false);
        show_data.set(false);
        file_name.set(file.name());
        saving.error.set(None);
        if !file.name().ends_with(".json") {
            return saving
                .error
                .set(Some(tr!("front.skillsForm.import.notJsonFile")));
        }
        leptos::task::spawn_local(async move {
            let text = JsFuture::from(file.text())
                .await
                .ok()
                .and_then(|v| v.as_string());
            if generation.try_get_untracked() != Some(n) {
                return;
            }
            match package(&file.name(), text.as_deref().unwrap_or_default()) {
                Ok(data) => parsed.set(Some(data)),
                Err(problem) => saving.error.set(Some(match problem {
                    FileError::Extension => tr!("front.skillsForm.import.notJsonFile"),
                    FileError::Json => tr!("front.skillsForm.import.invalidJson"),
                    FileError::Package => tr!("front.skillsForm.import.notPackage"),
                    FileError::MissingExport => tr!("front.skillsForm.import.requirements"),
                })),
            }
        });
    };
    let choose = move |_| {
        if let Some(input) = field.get_untracked() {
            if let Some(file) = input.files().and_then(|files| files.get(0)) {
                read(file);
            }
            input.set_value("");
        }
    };
    let dropped = move |event: web_sys::DragEvent| {
        event.prevent_default();
        if let Some(file) = event
            .data_transfer()
            .and_then(|d| d.files())
            .and_then(|f| f.get(0))
        {
            read(file);
        }
    };
    let submit = move || {
        let Ok(project) = Uuid::parse_str(&into.read_untracked()) else {
            return saving
                .error
                .set(Some(tr!("front.skillsForm.error.project")));
        };
        let Some(data) = parsed.get_untracked() else {
            return saving
                .error
                .set(Some(tr!("front.skillsForm.import.chooseFirst")));
        };
        if !projects
            .read_untracked()
            .iter()
            .any(|p| p.value == project.to_string())
        {
            return saving
                .error
                .set(Some(tr!("front.skillsForm.error.project")));
        }
        if !reviewed.get_untracked() {
            return saving
                .error
                .set(Some(tr!("front.skillsForm.import.review")));
        }
        let body = import_body(project, data, &strategy.read_untracked());
        saving.send(Method::POST, IMPORT.into(), body, Some(project));
    };
    view! {
        <Form title=tr!("front.skillsForm.skills.importTitle") save=tr!("front.skillsForm.common.import")
            open=open busy=saving.busy on_save=submit>
            <input node_ref=field type="file" accept=".json,application/json" hidden on:change=choose />
            <button type="button" class="vw-bouton" aria-label=tr!("front.skillsForm.import.package")
                on:click=move |_| { if let Some(input) = field.get_untracked() { input.click(); } }
                on:dragover=move |e: web_sys::DragEvent| e.prevent_default() on:drop=dropped>
                {icon(lu::LuUpload)}
                {move || if parsed.read().is_some() { tr!("front.skillsForm.import.loaded") } else { tr!("front.skillsForm.import.drop") }}
            </button>
            <p class="po-low">{file_name}</p>
            {move || saving.error.get().map(|message| view! { <p class="vw-champ-erreur" role="alert">{message}</p> })}
            {move || parsed.with(|it| it.as_ref().map(preview)).map(|summary| view! {
                <section aria-label=tr!("front.skillsForm.import.preview")>{summary}</section>
            })}
            <Select label=tr!("front.skillsForm.import.destination") choices=projects value=into titled=true />
            <Select label=tr!("front.skillsForm.import.ifExists") choices=choices value=strategy titled=true />
            <Show when=move || parsed.read().is_some()>
                <button type="button" class="vw-bouton" aria-expanded=move || show_data.get().to_string()
                    on:click=move |_| show_data.update(|v| *v = !*v)>
                    {tr!("front.skillsForm.import.preview")}
                </button>
                <Show when=move || show_data.get()>
                    <pre>{move || parsed.with(|v| serde_json::to_string_pretty(v).unwrap_or_default())}</pre>
                </Show>
                <label>
                    <input type="checkbox" prop:checked=reviewed
                        on:change=move |e| { reviewed.set(event_target_checked(&e)); saving.error.set(None); } />
                    {tr!("front.skillsForm.import.review")}
                </label>
            </Show>
        </Form>
    }
}

impl crate::reading::Known for Skill {
    fn id(&self) -> Uuid {
        self.id
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_trims_and_omits_empty_fields() {
        let id = Uuid::from_u128(83);
        assert_eq!(
            skill_body(None, id, " Work ", "  ", " , ", "", ""),
            json!({"project_id":id,"name":"Work"})
        );
        assert_eq!(
            skill_body(None, id, "Work", " A ", " one, , two ", "", ""),
            json!({"project_id":id,"name":"Work","description":"A","tags":["one","two"]})
        );
    }

    #[test]
    fn edits_keep_scope_templates_and_triggers_untouched_unless_requested() {
        let id = Uuid::from_u128(84);
        let before: Skill = serde_json::from_value(json!({
            "id":id,"project_id":Uuid::from_u128(1),"name":"A","description":"B","tags":["one","two"],
            "status":"active","context_template":" old\n","trigger_patterns":[{"pattern_type":"semantic"}],
            "cohesion":0.5
        })).unwrap();
        assert_eq!(at(before.id), format!("/api/skills/{id}"));
        let body =
            |s: &str, t: &str| skill_body(Some(&before), Uuid::nil(), "A", "B", "one, two", s, t);
        assert_eq!(body("active", " old\n"), json!({}));
        assert_eq!(body("dormant", " old\n"), json!({"status":"dormant"}));
        assert_eq!(
            body("active", "  new\n"),
            json!({"context_template":"  new\n"})
        );
        assert_eq!(
            skill_body(Some(&before), Uuid::nil(), "A", "", "", "active", ""),
            json!({"tags":[],"description":"","context_template":""})
        );
        assert_eq!(choices_from("archived"), &["archived"]);
        assert!(!choices_from("imported").contains(&"dormant"));
    }

    #[test]
    fn imports_preserve_the_entire_export_for_each_conflict_strategy() {
        let project = Uuid::from_u128(85);
        let export = json!({"schema_version":1,"metadata":{"source_project":"this"},"skill":{"name":"A"},
            "notes":[{"content":"review"}],"decisions":[],"protocols":[{"name":"hook"}],
            "signature":{"source_did": "fixture", "signature_hex": "fixture", "content_hash": "fixture", "signed_at": "2026-01-01T00:00:00Z"},"extra":{"future":true}});
        let parsed = package("test.json", &export.to_string()).unwrap();
        for strategy in ["skip", "merge", "replace"] {
            assert_eq!(
                import_body(project, parsed.clone(), strategy),
                json!({"project_id":project,"package":export,"conflict_strategy":strategy})
            );
        }
    }

    #[test]
    fn malformed_imports_never_reach_the_api() {
        assert_eq!(package("test.txt", "{}"), Err(FileError::Extension));
        assert_eq!(package("test.json", "{"), Err(FileError::Json));
        for (key, bad) in [
            ("schema_version", json!("1")),
            ("schema_version", json!(0)),
            ("schema_version", json!(4)),
            ("metadata", Value::Null),
            ("skill", json!({"name":""})),
            ("notes", json!("no")),
            ("decisions", Value::Null),
        ] {
            let mut export = json!({"schema_version":1,"metadata":{},"skill":{"name":"A"},"notes":[],"decisions":[]});
            export[key] = bad;
            assert_eq!(
                package("test.json", &export.to_string()),
                Err(FileError::Package)
            );
        }
    }

    #[test]
    fn imports_require_a_signed_export_with_notes() {
        let mut data = json!({"schema_version":3,"metadata":{},"skill":{"name":"A"},
            "notes":[{"content":"Sample"}],"decisions":[]});
        assert_eq!(
            package("test.json", &data.to_string()),
            Err(FileError::MissingExport)
        );
        data["signature"] = json!({"source_did": "fixture", "signature_hex": "fixture", "content_hash": "fixture", "signed_at": "2026-01-01T00:00:00Z"});
        data["notes"] = json!([]);
        assert_eq!(
            package("test.json", &data.to_string()),
            Err(FileError::MissingExport)
        );
    }

    #[test]
    fn partial_reads_keep_only_current_project_rows_and_shared_skills_once() {
        let (a, b) = (Uuid::from_u128(1), Uuid::from_u128(2));
        let skill = |n, project: Option<Uuid>| Skill {
            id: Uuid::from_u128(n),
            project_id: project,
            name: "Work".into(),
            description: String::new(),
            tags: vec![],
            status: "active".into(),
            context_template: None,
        };
        let shared = skill(3, None);
        let one = skill(4, Some(a));
        let mut batch = Batch::default();
        let mut seen = HashSet::new();
        batch.append(
            a,
            &mut seen,
            Ok(vec![
                shared.clone(),
                one.clone(),
                skill(5, Some(b)),
                one.clone(),
            ]),
        );
        batch.append(b, &mut seen, Ok(vec![shared.clone()]));
        assert_eq!(batch.rows, [shared, one]);
        let query = Query {
            workspace: "alpha".into(),
            projects: vec![a, b],
            revision: 0,
        };
        let answer = Answer::Ready((query.clone(), batch));
        for other in [
            Query {
                workspace: "beta".into(),
                ..query.clone()
            },
            Query {
                projects: vec![b],
                ..query.clone()
            },
            Query {
                revision: 1,
                ..query.clone()
            },
        ] {
            assert_eq!(current(&other, answer.clone()), Answer::Waiting);
        }
        let mut fresh = Batch::default();
        fresh.append(a, &mut HashSet::new(), Err(api::Failure::Unreachable));
        assert!(fresh.rows.is_empty());
        assert_eq!(fresh.error, Some(api::Failure::Unreachable));
    }

    #[test]
    fn ambiguous_posts_stay_locked_until_the_target_was_read_again_and_checked() {
        let project = Uuid::from_u128(2);
        let query = Query {
            workspace: "alpha".into(),
            projects: vec![project],
            revision: 1,
        };
        let refusal = |status| api::Failure::Refused {
            status,
            why: String::new(),
            code: None,
            fault: None,
        };
        assert_eq!(
            Submission::after_error(Some(project), &refusal(409)),
            Submission::Ready
        );
        for why in [
            api::Failure::Inconsistent,
            api::Failure::Late,
            api::Failure::Unreachable,
            api::Failure::Unreadable {
                what: "import".into(),
            },
            refusal(408),
            refusal(500),
        ] {
            let state = Submission::after_error(Some(project), &why);
            assert_eq!(state, Submission::Uncertain(project));
            assert!(!state.may_acknowledge(&query, &Answer::Waiting));
            assert!(!state.may_acknowledge(
                &query,
                &Answer::Ready(Batch {
                    error: Some(why),
                    rows: vec![]
                })
            ));
            let ready = Answer::Ready(Batch::default());
            assert!(!state.may_acknowledge(
                &Query {
                    projects: vec![Uuid::nil()],
                    ..query.clone()
                },
                &ready
            ));
            assert!(state.may_acknowledge(&query, &ready));
        }
    }
}
