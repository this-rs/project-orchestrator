//! To write a skill, to change what it says, to bring one from a file, and to have them found.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::notes::NoteSeen;
use po_contract::skills::{
    BringSkill, NewSkill, OnConflict, SkillBrought, SkillChange, SkillFile, SkillSeen, SkillsFound,
};
use serde_json::{Value, json};
use wasm_bindgen_futures::JsFuture;

use super::at;
use crate::api::{self, with_query};
use crate::nav::{self, Concept};
use crate::pages::notes::tags_in;
use crate::pages::parts::{filled, sends};
use crate::reading::reading;
use crate::shell::{Here, PageOf};
use crate::ui::{
    Choice, Fact, Field, Form, Select, TextArea, Tone, icon, percent, use_notices, words,
};
use crate::{tr, trn};

/// The projects of the workspace: a skill that one writes is of one of them.
pub fn projects(here: Here) -> Signal<Vec<Choice>> {
    Signal::derive(move || {
        let known = here.projects.ready().unwrap_or_default().into_iter();
        known
            .map(|it| Choice::new(it.id.to_string(), it.name))
            .collect()
    })
}

/// The project that is chosen first: the one that is looked at, or the first.
pub fn first_of(here: Here, chosen: String) -> RwSignal<String> {
    let known = here.projects.known().unwrap_or_default();
    let known: Vec<String> = known.iter().map(|it| it.id.to_string()).collect();
    let is_there = known.contains(&chosen);
    let first = known.into_iter().next().unwrap_or_default();
    RwSignal::new(if is_there { chosen } else { first })
}

#[component]
pub fn Write(project: String, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let project = first_of(here, project);
    let text = || RwSignal::new(String::new());
    let (name, description, tags) = (text(), text(), text());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(name) = filled(name) else {
            return wrong.set(Some(tr!("forms.error.name")));
        };
        let Ok(project_id) = project.read_untracked().parse() else {
            return wrong.set(Some(tr!("forms.error.project")));
        };
        let new = NewSkill {
            project_id,
            name,
            description: filled(description).unwrap_or_default(),
            tags: tags_in(&tags.read_untracked()),
        };
        let to = "/api/skills".to_string();
        sends(new, Method::POST, to, open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("siteSkills.skills.created"));
        });
    };
    view! {
        <Form title=tr!("siteSkills.skills.createTitle") save=tr!("ui.create") open=open busy=busy on_save=save>
            <Select label=tr!("forms.field.project") choices=projects(here) value=project titled=true />
            <Field label=tr!("forms.field.name") value=name error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.description") value=description />
            <Field label=tr!("forms.field.tags") hint=tr!("forms.placeholder.tags") value=tags />
        </Form>
    }
}

/// What it is called, and what it says of itself. Only what one changed is sent: an agent may have changed the rest.
#[component]
pub fn Rewrite(skill: SkillSeen, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let before = (
        skill.heading.name.clone(),
        skill.heading.description.clone().unwrap_or_default(),
        skill.tags.join(", "),
    );
    let name = RwSignal::new(before.0.clone());
    let description = RwSignal::new(before.1.clone());
    let tags = RwSignal::new(before.2.clone());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let id = skill.heading.id;
    let save = move || {
        let Some(name) = filled(name) else {
            return wrong.set(Some(tr!("forms.error.name")));
        };
        let description = filled(description).unwrap_or_default();
        let tags = tags.get_untracked();
        let change = SkillChange {
            name: Some(name).filter(|it| *it != before.0),
            description: Some(description).filter(|it| *it != before.1),
            tags: (tags != before.2).then(|| tags_in(&tags)),
            ..Default::default()
        };
        if change == SkillChange::default() {
            return open.set(false);
        }
        sends(change, Method::PUT, at(id), open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("front.catalog.saved"));
        });
    };
    view! {
        <Form title=tr!("front.skills.edit") save=tr!("siteSkills.common.save") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.name") value=name error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.description") value=description rows=5 />
            <Field label=tr!("forms.field.tags") hint=tr!("forms.placeholder.tags") value=tags />
        </Form>
    }
}

/// What an agent is told when it comes up, besides its notes.
#[component]
pub fn Template(skill: SkillSeen, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let id = skill.heading.id;
    let says = RwSignal::new(skill.context_template.unwrap_or_default());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let change = SkillChange {
            context_template: Some(says.get_untracked()),
            ..Default::default()
        };
        sends(change, Method::PUT, at(id), open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("siteSkills.skillDetail.template.templateSaved"));
        });
    };
    view! {
        <Form title=tr!("siteSkills.skillDetail.template.title") save=tr!("siteSkills.common.save") open=open busy=busy on_save=save>
            <TextArea label=tr!("siteSkills.skillDetail.template.ariaLabel") hint=tr!("siteSkills.skillDetail.template.placeholder")
                value=says error=wrong rows=12 autofocus=true />
        </Form>
    }
}

// ============================================================================
// From a file
// ============================================================================

/// What is done when the project has one of this name.
pub fn conflicts(skip: String, merge: String, replace: String) -> Vec<Choice> {
    let named = [("skip", skip), ("merge", merge), ("replace", replace)];
    named.map(|(value, label)| Choice::new(value, label)).into()
}

pub fn on_conflict(chosen: &str) -> OnConflict {
    match chosen {
        "merge" => OnConflict::Merge,
        "replace" => OnConflict::Replace,
        _ => OnConflict::Skip,
    }
}

/// What a file holds: as it was read, for the server, and what it says of itself.
#[derive(Clone)]
struct Package(Value, SkillFile);

async fn package_in(file: &web_sys::File) -> Result<Package, String> {
    if !file.name().to_lowercase().ends_with(".json") {
        return Err(tr!("forms.import.notJsonFile"));
    }
    let invalid = || tr!("forms.import.invalidJson");
    let text = JsFuture::from(file.text()).await.map_err(|_| invalid())?;
    package_of(&text.as_string().unwrap_or_default())
}

fn package_of(text: &str) -> Result<Package, String> {
    let whole: Value = serde_json::from_str(text).map_err(|_| tr!("forms.import.invalidJson"))?;
    let seen: SkillFile =
        serde_json::from_value(whole.clone()).map_err(|_| tr!("forms.import.notPackage"))?;
    match seen.skill.name.trim().is_empty() {
        true => Err(tr!("forms.import.notPackage")),
        false => Ok(Package(whole, seen)),
    }
}

/// How many notes, decisions and protocols it brings.
pub fn what_it_brings(file: &SkillFile) -> impl IntoView + use<> {
    let (notes, decisions, protocols) =
        (file.notes.len(), file.decisions.len(), file.protocols.len());
    view! {
        <Fact says=trn!("siteSkills.nouns.note.one", "siteSkills.nouns.note.other", notes) />
        <Fact says=trn!("siteSkills.nouns.decision.one", "siteSkills.nouns.decision.other", decisions) />
        {(protocols > 0).then(|| view! {
            <Fact says=trn!("siteSkills.nouns.protocol.one", "siteSkills.nouns.protocol.other", protocols) />
        })}
    }
}

/// Brings one that was exported from another project, and leads to it.
#[component]
pub fn Bring(project: String, open: RwSignal<bool>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let project = first_of(here, project);
    let conflict = RwSignal::new("skip".to_string());
    let field = NodeRef::<html::Input>::new();
    let (named, package) = (RwSignal::new(String::new()), RwSignal::new(None::<Package>));
    let (wrong, busy) = (RwSignal::new(None::<String>), RwSignal::new(false));
    let go = StoredValue::new_local(use_navigate());
    let take = move |file: web_sys::File| {
        named.set(file.name());
        package.set(None);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            let read = package_in(&file).await;
            // Another file was chosen while this one was read.
            if named.try_get_untracked() != Some(file.name()) {
                return;
            }
            match read {
                Ok(it) => package.set(Some(it)),
                Err(why) => wrong.set(Some(why)),
            }
        });
    };
    let chosen = move |_| {
        let Some(field) = field.get_untracked() else {
            return;
        };
        let file = field.files().and_then(|files| files.get(0));
        // The same one can be chosen again, once it was corrected.
        field.set_value("");
        if let Some(file) = file {
            take(file);
        }
    };
    let dropped = move |event: web_sys::DragEvent| {
        event.prevent_default();
        let files = event.data_transfer().and_then(|it| it.files());
        if let Some(file) = files.and_then(|files| files.get(0)) {
            take(file);
        }
    };
    let save = move || {
        let Some(Package(whole, _)) = package.get_untracked() else {
            return wrong.set(Some(tr!("forms.import.chooseFirst")));
        };
        let Ok(project_id) = project.read_untracked().parse() else {
            return wrong.set(Some(tr!("forms.error.project")));
        };
        let with = BringSkill {
            project_id,
            package: whole,
            conflict_strategy: on_conflict(&conflict.read_untracked()),
        };
        busy.set(true);
        let slug = here.slug.get_untracked();
        leptos::task::spawn_local(async move {
            match api::write::<SkillBrought>(Method::POST, "/api/skills/import", &with).await {
                Ok(it) => {
                    notices.done(brought(&it));
                    let page = Concept::Skills.one_at(&slug, &it.skill_id.to_string());
                    go.try_with_value(|go| go(nav::within(&page), Default::default()));
                    open.try_set(false);
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    let tone = move || match (package.read().is_some(), wrong.read().is_some()) {
        (true, _) => (Tone::Success, lu::LuCircleCheck),
        (_, true) => (Tone::Danger, lu::LuCircleAlert),
        _ => (Tone::Neutral, lu::LuUpload),
    };
    let preview = move || {
        package.get().map(|Package(_, file)| {
            let from = file.metadata.source_project.clone();
            let brings = what_it_brings(&file);
            view! {
                <section class="po-card" aria-label=tr!("forms.import.preview")>
                    <p><bdi>{file.skill.name}</bdi></p>
                    {(!file.skill.description.is_empty()).then(|| view! { <p class="po-row-says"><bdi>{file.skill.description}</bdi></p> })}
                    <div class="po-row-facts">
                        {brings}
                        {from.map(|from| view! { <Fact says=tr!("forms.import.from", project = from) /> })}
                    </div>
                </section>
            }
        })
    };
    let choices = conflicts(
        tr!("forms.import.conflictSkip"),
        tr!("forms.import.conflictMerge"),
        tr!("forms.import.conflictReplace"),
    );
    view! {
        <Form title=tr!("siteSkills.skills.importTitle") save=tr!("siteSkills.common.import") open=open busy=busy on_save=save>
            <div class="vw-champ">
                <span class="vw-champ-label">{tr!("forms.import.package")}</span>
                <button type="button" class=move || format!("po-drop {}", tone().0.class())
                    on:click=move |_| if let Some(field) = field.get_untracked() { field.click() }
                    on:dragover=move |event| event.prevent_default() on:drop=dropped>
                    {move || icon(tone().1)}
                    <span>{move || if package.read().is_some() { tr!("forms.import.loaded") } else { tr!("forms.import.drop") }}</span>
                    {move || (!named.read().is_empty()).then(|| view! { <bdi class="po-low">{named.get()}</bdi> })}
                </button>
                <input node_ref=field type="file" accept=".json,application/json" hidden aria-label=tr!("forms.import.package") on:change=chosen />
                {move || wrong.get().map(|says| view! { <p class="vw-champ-erreur" role="alert">{says}</p> })}
            </div>
            {preview}
            <Select label=tr!("forms.import.destination") choices=projects(here) value=project titled=true />
            <Select label=tr!("forms.import.ifExists") choices=choices value=conflict titled=true />
        </Form>
    }
}

pub fn brought(it: &SkillBrought) -> String {
    let (notes, decisions) = (it.notes_created, it.decisions_imported);
    tr!(
        "siteSkills.skills.imported",
        notes = notes,
        decisions = decisions
    )
}

// ============================================================================
// Found by PO
// ============================================================================

/// There is none yet: how many notes a project has, out of those that are needed, then what looks for them.
#[component]
pub fn ToBeFound(
    /// The project that is looked at.
    chosen: RwSignal<String>,
    write: Callback<()>,
    found: Callback<()>,
) -> impl IntoView {
    /// Under that, the server finds no group in them (`MIN_NOTES`, `src/skills/detection.rs`).
    const NEEDED: usize = 15;
    let (here, notices) = (Here::using(), use_notices());
    let project = Memo::new(move |_| {
        let known = here.projects.ready().unwrap_or_default();
        let is_it = |id: &str| known.iter().find(|it| it.id.to_string() == id);
        let it = is_it(&chosen.read()).or(known.first());
        it.map(|it| (it.id, it.name.clone()))
    });
    let notes = reading(move || {
        let project = project.get().map(|(id, _)| id.to_string());
        let query = [("project_id", project.as_deref()), ("limit", Some("1"))];
        let at = with_query("/api/notes", &query);
        async move {
            api::get::<PageOf<NoteSeen>>(&at)
                .await
                .map(|page| page.total)
        }
    });
    let looks = RwSignal::new(false);
    let look = move |_| {
        let Some((id, _)) = project.get_untracked() else {
            return;
        };
        looks.set(true);
        leptos::task::spawn_local(async move {
            let with = json!({ "project_id": id });
            let at = "/api/admin/detect-skills";
            match api::write::<SkillsFound>(Method::POST, at, &with).await {
                Ok(it) if it.is_not_enough() => {
                    notices.but(tr!("siteSkills.skills.detectFallback"));
                }
                Ok(it) => {
                    let (created, updated) = (it.skills_created, it.skills_updated);
                    notices.done(tr!(
                        "siteSkills.skills.detected",
                        created = created,
                        updated = updated
                    ));
                    found.try_run(());
                }
                Err(why) => notices.failed(why.said()),
            }
            looks.try_set(false);
        });
    };
    let ready = Memo::new(move |_| notes.ready().is_some_and(|n| n >= NEEDED));
    let progress = move || {
        let (n, (_, name)) = (notes.ready()?, project.get()?);
        let share = (n as f64 / NEEDED as f64).min(1.0);
        let filled = format!("width:{}", percent(share));
        let tone = if ready.get() {
            Tone::Success
        } else {
            Tone::Progress
        };
        let left = if ready.get() {
            tr!("siteSkills.skills.empty.ready")
        } else {
            tr!("siteSkills.skills.empty.moreNeeded", count = NEEDED - n)
        };
        Some(view! {
            <div class="po-to-be-found">
                <p><bdi>{name}</bdi><span>{tr!("siteSkills.skills.empty.progress", count = n, min = NEEDED)}</span></p>
                <span class=format!("po-level {}", tone.class()) aria-hidden="true"><span style=filled></span></span>
                <p class="po-low">{left}</p>
            </div>
        })
    };
    view! {
        <div class="po-empty">
            <p class="po-empty-title">{tr!("siteSkills.skills.empty.title")}</p>
            <p>{words::preview(&tr!("siteSkills.skills.empty.hint"))}</p>
            {progress}
            <div class="po-page-does">
                <Show when=move || ready.get()>
                    <button type="button" class="vw-bouton vw-bouton--primaire" disabled=looks aria-busy=move || looks.get().to_string() on:click=look>
                        {icon(lu::LuSparkles)}
                        {move || if looks.get() { tr!("siteSkills.skills.empty.detecting") } else { tr!("siteSkills.skills.empty.run") }}
                    </button>
                </Show>
                <button type="button" class="vw-bouton" on:click=move |_| write.run(())>{icon(lu::LuPlus)}{tr!("siteSkills.skills.empty.create")}</button>
            </div>
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_shown_before_it_is_sent_and_goes_as_it_is() {
        let text = r#"{"schema_version":3,"metadata":{"format":"po-skill/v1","source_project":"atelier"},
            "skill":{"name":"Ports","tags":["net"]},"notes":[{"note_type":"tip","content":"6600"}],"decisions":[],"new":1}"#;
        let Package(whole, seen) = package_of(text).ok().unwrap();
        assert_eq!((seen.skill.name.as_str(), seen.notes.len()), ("Ports", 1));
        assert_eq!(seen.metadata.source_project.as_deref(), Some("atelier"));
        // What this screen does not know of it is not lost.
        assert_eq!(whole["new"], 1);
        assert!(package_of("{").is_err());
        assert!(package_of(r#"{"skill":{"name":"x"}}"#).is_err());
        assert!(package_of(&text.replace("Ports", " ")).is_err());
    }
}
