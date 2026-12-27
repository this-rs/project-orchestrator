//! Project policy and note consent are separate decisions. Neither editor
//! sends anything until the user submits it. A retraction is explicit.
use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::consent::{SharingAction, SharingConsent, SharingMode, SharingPolicy};
use po_contract::notes::{NoteSeen, NoteType};
use serde_json::{Value, json};
use uuid::Uuid;

use super::{notes, operations::show, projects};
use crate::api;
use crate::reading::{Reading, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Choice, Field, Form, Section, Select, use_notices};

fn changed() -> String {
    tr!("front.sharing.changed")
}

fn label(value: SharingConsent) -> String {
    match value {
        SharingConsent::NotSet => tr!("forms.default"),
        SharingConsent::ExplicitAllow => tr!("front.sharing.allow"),
        SharingConsent::ExplicitDeny => tr!("front.sharing.deny"),
        SharingConsent::PolicyAuto => tr!("front.sharing.auto"),
    }
}

fn patch(before: &SharingPolicy, after: &SharingPolicy) -> Value {
    let mut body = json!({});
    if before.enabled != after.enabled {
        body["enabled"] = json!(after.enabled);
    }
    if before.mode != after.mode {
        body["mode"] = json!(after.mode);
    }
    if before.min_shareability_score != after.min_shareability_score {
        body["min_shareability_score"] = json!(after.min_shareability_score);
    }
    // A replacement map must include every unedited rule. An empty map
    // removes the last override and must be distinguished from omission.
    if before.type_overrides != after.type_overrides {
        body["type_overrides"] = json!(after.type_overrides);
    }
    body
}

#[component]
pub(super) fn Policy(slug: StoredValue<String>) -> impl IntoView {
    let open = RwSignal::new(false);
    view! {
        <button type="button" class="vw-bouton" on:click=move |_| open.set(true)>{tr!("front.sharing.policy")}</button>
        <Show when=move || open.get()>
            <LoadPolicy slug=slug open=open />
        </Show>
    }
}

#[component]
fn LoadPolicy(slug: StoredValue<String>, open: RwSignal<bool>) -> impl IntoView {
    let url = StoredValue::new(format!(
        "{}/sharing/policy",
        projects::at(&slug.read_value())
    ));
    let policy = reading(move || async move { api::get::<SharingPolicy>(&url.get_value()).await });
    show(policy, move |before| {
        view! {<PolicyForm url=url before=before open=open />}.into_any()
    })
}

async fn save_policy(
    url: String,
    before: SharingPolicy,
    after: SharingPolicy,
) -> Result<(), String> {
    let read = async || api::get::<SharingPolicy>(&url).await.map_err(|e| e.said());
    if read().await? != before {
        return Err(changed());
    }
    let body = patch(&before, &after);
    let response: SharingPolicy = api::write(Method::PUT, &url, &body)
        .await
        .map_err(|e| e.said())?;
    if response != after || read().await? != after {
        return Err(changed());
    }
    Ok(())
}

#[component]
fn PolicyForm(
    url: StoredValue<String>,
    before: SharingPolicy,
    open: RwSignal<bool>,
) -> impl IntoView {
    let enabled = RwSignal::new(before.enabled);
    let mode = RwSignal::new(
        match before.mode {
            SharingMode::Manual => "manual",
            SharingMode::Suggest => "suggest",
            SharingMode::Auto => "auto",
        }
        .to_owned(),
    );
    let modes = vec![
        Choice::new("manual", tr!("front.personaForm.manual")),
        Choice::new("suggest", tr!("front.sharing.suggest")),
        Choice::new("auto", tr!("front.sharing.auto")),
    ];
    let score = RwSignal::new(before.min_shareability_score.to_string());
    let rules = notes::KINDS
        .into_iter()
        .chain([NoteType::Rfc])
        .map(|kind| {
            let value = match before.type_overrides.get(&kind.to_string()) {
                Some(SharingAction::Auto) => "auto",
                Some(SharingAction::Never) => "never",
                Some(SharingAction::Review) => "review",
                None => "",
            };
            (kind, RwSignal::new(value.to_owned()))
        })
        .collect::<Vec<_>>();
    let choices = vec![
        Choice::new("", tr!("forms.default")),
        Choice::new("never", tr!("projects.detail.never")),
        Choice::new("review", tr!("siteRest.lifecycle.step.review")),
        Choice::new("auto", tr!("front.sharing.auto")),
    ];
    let fields = rules.iter().copied().map(|(kind, value)| view! {
        <Select label=notes::word_of(kind) choices=choices.clone() value=value titled=true />
    }).collect_view();
    let before = StoredValue::new(before);
    let (error, busy) = (RwSignal::new(None::<String>), RwSignal::new(false));
    let notices = use_notices();
    let save = move || {
        if busy.get_untracked() {
            return;
        }
        let old = before.get_value();
        let mut next = old.clone();
        let Ok(value) = score.get_untracked().trim().parse::<f64>() else {
            return error.set(Some(tr!("front.sharing.threshold")));
        };
        if !(0.0..=1.0).contains(&value) {
            return error.set(Some(tr!("front.sharing.threshold")));
        }
        next.min_shareability_score = value;
        next.enabled = enabled.get_untracked();
        next.mode = match mode.get_untracked().as_str() {
            "manual" => SharingMode::Manual,
            "suggest" => SharingMode::Suggest,
            "auto" => SharingMode::Auto,
            _ => return error.set(Some(changed())),
        };
        for (kind, rule) in &rules {
            let action = match rule.get_untracked().as_str() {
                "auto" => SharingAction::Auto,
                "never" => SharingAction::Never,
                "review" => SharingAction::Review,
                "" => {
                    next.type_overrides.remove(&kind.to_string());
                    continue;
                }
                _ => return error.set(Some(changed())),
            };
            next.type_overrides.insert(kind.to_string(), action);
        }
        if old == next {
            return open.set(false);
        }
        error.set(None);
        busy.set(true);
        leptos::task::spawn_local(async move {
            let result = save_policy(url.get_value(), old, next).await;
            busy.try_set(false);
            match result {
                Ok(()) => {
                    open.try_set(false);
                    notices.done(tr!("front.catalog.saved"));
                }
                Err(why) => {
                    error.try_set(Some(why));
                }
            }
        });
    };
    view! {
        <Form title=tr!("front.sharing.policy") save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
            <label><input type="checkbox" prop:checked=enabled on:change=move |ev|enabled.set(event_target_checked(&ev)) />" "{tr!("front.ops.enabled")}</label>
            <Select label=tr!("front.sharing.mode") choices=modes value=mode titled=true />
            <Field label=tr!("front.sharing.threshold") value=score />
            <h3>{tr!("forms.field.type")}</h3>
            {fields}
            {move ||error.get().map(|why|view!{<p role="alert">{why}</p>})}
        </Form>
    }
}

#[component]
pub(super) fn Consent(
    id: Uuid,
    it: Memo<Option<NoteSeen>>,
    note: Reading<NoteSeen>,
) -> impl IntoView {
    let edit = RwSignal::new(None::<(SharingConsent, Option<Uuid>)>);
    let start = move |_| {
        if let Some(item) = it.get_untracked().filter(|n| n.id == id)
            && let Some(consent) = item.sharing_consent
        {
            edit.set(Some((consent, item.project_id)));
        }
    };
    view! {
        <Show when=move || it.read().as_ref().is_some_and(|n|n.sharing_consent.is_some())>
            <Section title=tr!("nav.concepts.sharing")>
                <p>{move ||it.read().as_ref().and_then(|n|n.sharing_consent).map(label)}</p>
                <button type="button" class="vw-bouton" on:click=start>{tr!("front.sharing.consent")}</button>
            </Section>
        </Show>
        {move || edit.get().map(|(before, project)| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() {edit.set(None);});
            view! {<ConsentForm id=id project=project before=before open=open note=note />}
        })}
    }
}

async fn save_consent(
    id: Uuid,
    project: Option<Uuid>,
    before: SharingConsent,
    action: String,
    slug: Option<String>,
    reason: String,
) -> Result<(), String> {
    let at = format!("/api/notes/{id}");
    let read = async || {
        let row: NoteSeen = api::get(&at).await.map_err(|e| e.said())?;
        if row.id != id || row.project_id != project {
            return Err(changed());
        }
        row.sharing_consent.ok_or_else(changed)
    };
    if read().await? != before {
        return Err(changed());
    }
    let expected = if action == "retract" {
        let slug = slug.ok_or_else(changed)?;
        let mut data = json!({"note_id":id});
        if !reason.trim().is_empty() {
            data["reason"] = json!(reason.trim());
        }
        let url = format!("{}/sharing/retract", projects::at(&slug));
        let ack: Value = api::write(Method::POST, &url, &data)
            .await
            .map_err(|e| e.said())?;
        if ack["retracted"] != true
            || ack["event_recorded"] != true
            || ack["tombstone_persisted"] != true
            || ack["content_hash"] != format!("note:{id}")
        {
            return Err(changed());
        }
        SharingConsent::ExplicitDeny
    } else {
        let decision = match action.as_str() {
            "not_set" => SharingConsent::NotSet,
            "explicit_allow" => SharingConsent::ExplicitAllow,
            "explicit_deny" => SharingConsent::ExplicitDeny,
            _ => return Err(changed()),
        };
        let url = format!("{at}/sharing/consent");
        let ack: Value = api::write(Method::PUT, &url, &json!({"consent":decision}))
            .await
            .map_err(|e| e.said())?;
        if ack["note_id"] != json!(id)
            || ack["consent"] != json!(decision)
            || ack["updated"] != true
        {
            return Err(changed());
        }
        decision
    };
    if read().await? != expected {
        return Err(changed());
    }
    Ok(())
}

#[component]
fn ConsentForm(
    id: Uuid,
    project: Option<Uuid>,
    before: SharingConsent,
    open: RwSignal<bool>,
    note: Reading<NoteSeen>,
) -> impl IntoView {
    let notices = use_notices();
    let value = RwSignal::new(before.as_db_str().to_owned());
    let reason = RwSignal::new(String::new());
    let mut choices = [
        SharingConsent::NotSet,
        SharingConsent::ExplicitAllow,
        SharingConsent::ExplicitDeny,
    ]
    .into_iter()
    .map(|v| Choice::new(v.as_db_str(), label(v)))
    .collect::<Vec<_>>();
    if before == SharingConsent::PolicyAuto {
        choices.push(Choice::new(before.as_db_str(), label(before)));
    }
    // Workspace membership and the note load independently. A late project
    // must enable retraction without closing the form or clearing the draft.
    // Denial alone also does not prove a signed tombstone was recorded.
    let here = Here::using();
    let slug = Memo::new(move |_| {
        let project = project?;
        here.projects
            .ready()?
            .into_iter()
            .find(|p| p.id == project)
            .map(|p| p.slug)
    });
    let choices = Signal::derive(move || {
        let mut available = choices.clone();
        if slug.get().is_some() {
            available.push(Choice::new("retract", tr!("front.sharing.retract")));
        }
        available
    });
    let (error, busy) = (RwSignal::new(None::<String>), RwSignal::new(false));
    let save = move || {
        if busy.get_untracked() {
            return;
        }
        let action = value.get_untracked();
        if action == before.as_db_str() {
            return open.set(false);
        }
        error.set(None);
        busy.set(true);
        let reason = reason.get_untracked();
        let slug = slug.get_untracked();
        leptos::task::spawn_local(async move {
            let result = save_consent(id, project, before, action, slug, reason).await;
            busy.try_set(false);
            note.again();
            match result {
                Ok(()) => {
                    open.try_set(false);
                    notices.done(tr!("front.catalog.saved"));
                }
                Err(why) => {
                    error.try_set(Some(why));
                }
            }
        });
    };
    view! {
        <Form title=tr!("front.sharing.consent") save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
            <Select label=tr!("nav.concepts.sharing") choices=choices value=value titled=true />
            <Show when=move ||value.read().as_str()=="retract">
                <p>{tr!("front.sharing.retractHelp")}</p>
                <Field label=tr!("forms.field.reason") value=reason />
            </Show>
            {move ||error.get().map(|why|view!{<p role="alert">{why}</p>})}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn threshold_edit_leaves_type_overrides_and_l3_untouched() {
        let mut previous = SharingPolicy::default();
        previous
            .type_overrides
            .insert("tip".into(), SharingAction::Never);
        let mut next = previous.clone();
        next.min_shareability_score = 0.8;
        assert_eq!(
            patch(&previous, &next),
            json!({"min_shareability_score":0.8})
        );
        next = previous.clone();
        next.type_overrides.clear();
        assert_eq!(patch(&previous, &next), json!({"type_overrides":{}}));
    }
}
