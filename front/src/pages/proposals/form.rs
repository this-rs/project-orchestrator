//! The proposal itself. Its author, project and lifecycle are never part of a PATCH.
use gloo_net::http::Method;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::notes::NoteImportance;
use po_contract::rfcs::{RfcSection, RfcSeen};
use serde::Serialize;
use uuid::Uuid;

use super::{at, with_all};
use crate::api;
use crate::nav::{self, Concept};
use crate::pages::parts::AddButton;
use crate::shell::Here;
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, Status, TextArea, use_notices};

#[derive(Debug, Serialize, Default, PartialEq)]
struct ProposalBody {
    #[serde(skip_serializing_if = "Option::is_none")]
    project_id: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sections: Option<Vec<RfcSection>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    importance: Option<NoteImportance>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tags: Option<Vec<String>>,
}

#[derive(Debug, PartialEq)]
enum Invalid {
    Title,
    ReservedTag,
}

#[derive(Debug)]
struct Submission {
    method: Method,
    path: String,
    body: ProposalBody,
}

/// Preserve unedited values verbatim, including older tags that themselves contain commas.
/// Clearing all sections or tags is different from leaving them unchanged.
fn submission(
    before: Option<&RfcSeen>,
    project_id: Option<Uuid>,
    title: &str,
    sections: Vec<RfcSection>,
    importance: NoteImportance,
    tags: &str,
) -> Result<Option<Submission>, Invalid> {
    if title.trim().is_empty() {
        return Err(Invalid::Title);
    }
    let tags = if before.is_some_and(|it| it.tags.join(", ") == tags) {
        None
    } else {
        let tags: Vec<_> = tags
            .split(',')
            .map(str::trim)
            .filter(|tag| !tag.is_empty())
            .map(str::to_string)
            .collect();
        if tags
            .iter()
            .any(|tag| tag.starts_with("rfc-run:") || tag.starts_with("rfc-status:"))
        {
            return Err(Invalid::ReservedTag);
        }
        Some(tags)
    };
    let body = ProposalBody {
        project_id: if before.is_none() { project_id } else { None },
        title: before
            .is_none_or(|it| it.title != title)
            .then(|| title.trim().to_owned()),
        sections: before
            .is_none_or(|it| it.sections != sections)
            .then_some(sections),
        importance: before
            .is_none_or(|it| it.importance != importance)
            .then_some(importance),
        tags,
    };
    if body == ProposalBody::default() {
        return Ok(None);
    }
    let (method, path) = match before {
        Some(it) => (Method::PATCH, at(it.id)),
        None => (Method::POST, "/api/rfcs".to_string()),
    };
    Ok(Some(Submission { method, path, body }))
}

#[derive(Clone, Copy)]
struct Part {
    heading: RwSignal<String>,
    text: RwSignal<String>,
}

impl Part {
    fn new(heading: String, text: String) -> Self {
        Self {
            heading: RwSignal::new(heading),
            text: RwSignal::new(text),
        }
    }
    fn section(&self) -> RfcSection {
        RfcSection {
            title: self.heading.get_untracked(),
            content: self.text.get_untracked(),
        }
    }
}

#[component]
pub(crate) fn ProposalForm(
    open: RwSignal<bool>,
    #[prop(optional)] before: Option<RfcSeen>,
    #[prop(optional)] project: String,
    on_saved: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let go = StoredValue::new_local(use_navigate());
    let creating = before.is_none();
    let (heading, save) = if creating {
        (tr!("front.rfcForm.new"), tr!("ui.create"))
    } else {
        (tr!("front.rfcForm.edit"), tr!("siteKnowledge.note.save"))
    };
    let title = RwSignal::new(
        before
            .as_ref()
            .map(|it| it.title.clone())
            .unwrap_or_default(),
    );
    let tags = RwSignal::new(
        before
            .as_ref()
            .map(|it| it.tags.join(", "))
            .unwrap_or_default(),
    );
    let level = before.as_ref().map(|it| it.importance).unwrap_or_default();
    let importance = RwSignal::new(level.to_string());
    let levels: Vec<_> = NoteImportance::all()
        .into_iter()
        .map(|it| Choice::new(it.to_string(), it.word()))
        .collect();
    let parts = before
        .iter()
        .flat_map(|it| &it.sections)
        .map(|it| Part::new(it.title.clone(), it.content.clone()))
        .collect::<Vec<_>>();
    let parts = RwSignal::new(parts);
    let add = move || parts.update(|all| all.push(Part::new(String::new(), String::new())));

    let project = RwSignal::new(project);
    let choices = Signal::derive(move || {
        let all = here.projects.ready().unwrap_or_default().into_iter();
        with_all(
            tr!("forms.globalProject"),
            all.map(|it| Choice::new(it.id.to_string(), it.name)),
        )
    });
    let busy = RwSignal::new(false);
    let untitled = RwSignal::new(None);
    let reserved = RwSignal::new(None);
    let failure = RwSignal::new(None::<String>);
    let write = move || {
        failure.set(None);
        let id = project.get_untracked();
        let project_id = if creating && !id.is_empty() {
            match id.parse::<Uuid>() {
                Ok(id) if here.project_named(&id.to_string()).is_some() => Some(id),
                _ => return failure.set(Some(tr!("front.rfcForm.unknownProject"))),
            }
        } else {
            None
        };
        let request = submission(
            before.as_ref(),
            project_id,
            &title.read_untracked(),
            parts.read_untracked().iter().map(Part::section).collect(),
            importance.read_untracked().parse().unwrap_or(level),
            &tags.read_untracked(),
        );
        let send = match request {
            Err(Invalid::Title) => return untitled.set(Some(tr!("forms.error.title"))),
            Err(Invalid::ReservedTag) => return reserved.set(Some(tr!("front.rfcForm.reserved"))),
            Ok(None) => return open.set(false),
            Ok(Some(send)) => send,
        };
        busy.set(true);
        let slug = here.slug.get_untracked();
        leptos::task::spawn_local(async move {
            match api::write::<RfcSeen>(send.method, &send.path, &send.body).await {
                Ok(saved) => {
                    on_saved.try_run(());
                    open.try_set(false);
                    if creating {
                        // A global RFC is absent from the workspace list. Read it by id.
                        let to = Concept::Proposals.one_at(&slug, &saved.id.to_string());
                        notices.done(tr!("front.rfcForm.created"));
                        go.try_with_value(|go| go(nav::within(&to), Default::default()));
                    } else {
                        notices.done(tr!("front.rfcForm.updated"));
                    }
                }
                Err(why) => {
                    failure.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    view! {
        <Form title=heading save=save open=open busy=busy on_save=write>
            <Field label=tr!("forms.field.title") value=title error=untitled autofocus=true />
            {creating.then(|| view! {
                <Select label=tr!("forms.field.project") choices=choices value=project titled=true />
                <Show when=move || project.read().is_empty()>
                    <p class="po-hint">{tr!("front.rfcForm.global")}</p>
                </Show>
            })}
            <div class="po-form-pair">
                <Select label=tr!("forms.field.importance") choices=levels value=importance titled=true />
                <Field label=tr!("forms.field.tags") hint=tr!("forms.placeholder.tags") value=tags error=reserved />
            </div>
            <h3>{tr!("siteKnowledge.rfc.sections")}</h3>
            <For each=move || parts.get() key=|part| part.heading let(part)>
                <div class="po-card po-form">
                    <Field label=tr!("front.rfcForm.sectionTitle") value=part.heading />
                    <TextArea label=tr!("siteKnowledge.rfc.content") value=part.text rows=5 />
                    <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit"
                        on:click=move |_| parts.update(|all| all.retain(|it| it.heading != part.heading))>
                        {tr!("front.rfcForm.remove")}
                    </button>
                </div>
            </For>
            <AddButton says=tr!("front.rfcForm.add") on_press=add />
            {move || failure.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use NoteImportance::{Critical, High, Medium};

    fn existing() -> RfcSeen {
        serde_json::from_value(json!({
            "id": "00000000-0000-0000-0000-000000000001",
            "title": "Global plan",
            "sections": [{ "title": "Design", "content": "  A\n\nB\n" }],
            "importance": "high", "tags": ["a,b", "#legacy"],
            "status": "under_review", "protocol_run_id": "known", "current_state": "review",
            "created_at": "2026-01-01T14:00:00Z", "created_by": "api"
        }))
        .unwrap()
    }

    #[test]
    fn post_carries_project_and_sections_in_order() {
        let sections = vec![
            RfcSection {
                title: "Why".into(),
                content: "  A\n".into(),
            },
            RfcSection {
                title: "How".into(),
                content: "B".into(),
            },
        ];
        let sent = submission(
            None,
            Some(Uuid::nil()),
            "  Global plan  ",
            sections,
            High,
            " this , , obrain ",
        )
        .unwrap()
        .unwrap();
        assert_eq!(sent.method, Method::POST);
        assert_eq!(sent.path, "/api/rfcs");
        assert_eq!(
            serde_json::to_value(sent.body).unwrap(),
            json!({
                "project_id": Uuid::nil(), "title": "Global plan",
                "sections": [{"title":"Why","content":"  A\n"}, {"title":"How","content":"B"}],
                "importance": "high", "tags": ["this","obrain"]
            })
        );
    }

    #[test]
    fn global_post_omits_project_but_includes_sections() {
        let sent = submission(None, None, "Discussion", vec![], Medium, "")
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value(sent.body).unwrap(),
            json!({"title":"Discussion","sections":[],"importance":"medium","tags":[]})
        );
    }

    #[test]
    fn rename_preserves_unedited_tags_sections_project_and_lifecycle() {
        let it = existing();
        let sent = submission(
            Some(&it),
            Some(Uuid::nil()),
            "A new name",
            it.sections.clone(),
            High,
            "a,b, #legacy",
        )
        .unwrap()
        .unwrap();
        assert_eq!(sent.method, Method::PATCH);
        assert_eq!(sent.path, format!("/api/rfcs/{}", it.id));
        assert_eq!(
            serde_json::to_value(sent.body).unwrap(),
            json!({"title":"A new name"})
        );
    }

    #[test]
    fn patch_can_clear_both_lists_and_change_importance_without_a_title() {
        let it = existing();
        let sent = submission(Some(&it), None, &it.title, vec![], Critical, "")
            .unwrap()
            .unwrap();
        assert_eq!(
            serde_json::to_value(sent.body).unwrap(),
            json!({"sections":[],"importance":"critical","tags":[]})
        );
    }

    #[test]
    fn blank_title_and_reserved_lifecycle_tags_are_rejected() {
        assert_eq!(
            submission(None, None, "  ", vec![], High, "").unwrap_err(),
            Invalid::Title
        );
        for tags in ["new, rfc-status:approved", "rfc-run:unknown"] {
            assert_eq!(
                submission(None, None, "Name", vec![], High, tags).unwrap_err(),
                Invalid::ReservedTag
            );
        }
    }

    #[test]
    fn unchanged_form_sends_nothing() {
        let it = existing();
        assert!(
            submission(
                Some(&it),
                None,
                &it.title,
                it.sections.clone(),
                High,
                "a,b, #legacy"
            )
            .unwrap()
            .is_none()
        );
    }
}
