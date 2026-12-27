//! A local publication has its own ID. Search may federate, so resolve that ID
//! directly and require the server to stay local when importing it too.
use super::*;

const ROOT: &str = "/api/registry";

#[derive(Deserialize)]
struct Published {
    id: Uuid,
    is_remote: bool,
    name: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Entry {
    id: Uuid,
    source_project_id: Uuid,
    name: String,
    package: Value,
}

async fn local(id: Uuid) -> api::Asked<Entry> {
    let entry: Entry = api::get(&format!("{ROOT}/{id}")).await?;
    if entry.id != id || entry.package["skill"]["name"] != entry.name {
        return Err(api::Failure::Inconsistent);
    }
    Ok(entry)
}

fn destination(value: &str, projects: &[Choice], source: Uuid) -> Option<Uuid> {
    let id = Uuid::parse_str(value).ok()?;
    (id != source && projects.iter().any(|p| p.value == value)).then_some(id)
}

fn import(project: Uuid) -> Value {
    json!({"project_id": project, "conflict_strategy": "skip", "local_only": true})
}

fn review(data: &Value, checked: RwSignal<bool>, consent: String) -> AnyView {
    if validate_package(data).is_err() {
        return view! { <p role="alert">{tr!("front.skillsForm.import.requirements")}</p> }
            .into_any();
    }
    let full = serde_json::to_string_pretty(data).unwrap_or_default();
    view! {
        <section aria-label=tr!("front.skillsForm.import.preview")>
            <p>{preview(data)}</p>
            <details>
                <summary>{tr!("front.skillsForm.import.preview")}</summary>
                <pre>{full}</pre>
            </details>
        </section>
        <label>
            <input type="checkbox" prop:checked=checked
                on:change=move |e| checked.set(event_target_checked(&e)) />
            {consent}
        </label>
    }
    .into_any()
}

#[component]
pub(super) fn Publish(
    open: RwSignal<bool>,
    source: Skill,
    projects: Signal<Vec<Choice>>,
    writes: Writes,
    receipt: RwSignal<Option<(String, Uuid)>>,
    workspace: String,
) -> impl IntoView {
    let saving = Saving::new(open, writes);
    let checked = RwSignal::new(false);
    let Some(project) = source.project_id else {
        return ().into_any();
    };
    let id = source.id;
    let owner = projects
        .read_untracked()
        .iter()
        .find(|it| it.value == project.to_string())
        .map(|it| it.label.clone())
        .unwrap_or_default();
    let export = format!(
        "{}/export?source_project_name={}",
        at(id),
        api::encoded(&owner)
    );
    let package = reading(move || {
        let export = export.clone();
        async move { api::get::<Value>(&export).await }
    });
    let submit = move || {
        let Answer::Ready(data) = package.state.get_untracked() else {
            return;
        };
        if !checked.get_untracked()
            || validate_package(&data).is_err()
            || data["skill"]["name"] != source.name
        {
            return saving.error.set(Some(tr!("front.registry.review")));
        }
        if !saving.begin() {
            return;
        }
        let workspace = workspace.clone();
        leptos::task::spawn_local(async move {
            let body = json!({"skill_id": id, "project_id": project});
            let posted =
                api::write::<Published>(Method::POST, "/api/registry/publish", &body).await;
            // Keep the receipt on the workspace page, even if the sheet closed.
            let confirmed = match posted {
                Ok(summary) if !summary.is_remote && data["skill"]["name"] == summary.name => {
                    receipt.try_set(Some((workspace, summary.id)));
                    local(summary.id).await.is_ok_and(|entry| {
                        entry.source_project_id == project
                            && ["skill", "notes", "decisions", "protocols", "schema_version"]
                                .iter()
                                .all(|key| data[*key] == entry.package[*key])
                    })
                }
                _ => false,
            };
            writes.submission.try_set(Submission::Ready);
            open.try_set(false);
            if confirmed {
                saving.notices.done(tr!("front.registry.published"));
            } else {
                saving.notices.but(tr!("front.registry.unverified"));
            }
        });
    };
    view! {
        <Form title=tr!("front.registry.publish") save=tr!("front.registry.publish")
            open=open busy=saving.busy on_save=submit>
            {move || match package.get() {
                Answer::Waiting => view! { <p>{tr!("ui.loading")}</p> }.into_any(),
                Answer::Failed(_) => view! { <p role="alert">{tr!("front.skillsForm.skillDetail.loadFailed")}</p> }.into_any(),
                Answer::Ready(data) => review(&data, checked, tr!("front.registry.review")),
            }}
            {move || saving.error.get().map(|message| view! { <p role="alert">{message}</p> })}
        </Form>
    }.into_any()
}

#[component]
pub(super) fn FromRegistry(
    open: RwSignal<bool>,
    projects: Signal<Vec<Choice>>,
    writes: Writes,
    recent: Option<Uuid>,
) -> impl IntoView {
    let saving = Saving::new(open, writes);
    let value = RwSignal::new(recent.map(|id| id.to_string()).unwrap_or_default());
    let into = RwSignal::new(String::new());
    let checked = RwSignal::new(false);
    let key = Memo::new(move |_| Uuid::parse_str(value.read().trim()).ok());
    // reading() retains the last success while a second ID is loading. Keep
    // both the preview and submission bound to the exact ID that was read.
    let loaded = reading(move || {
        let id = key.get();
        async move {
            Ok(match id {
                Some(id) => Some((id, local(id).await)),
                None => None,
            })
        }
    });
    let current = Memo::new(move |_| {
        let (id, result) = loaded.ready().flatten()?;
        (key.get() == Some(id)).then_some(result)
    });
    Effect::new(move |_| {
        key.track();
        into.set(String::new());
    });
    Effect::new(move |_| {
        into.track();
        checked.set(false);
        saving.error.set(None);
    });
    let choices = Signal::derive(move || {
        let mut choices = vec![Choice::new("", tr!("front.registry.choose"))];
        if let Some(Ok(entry)) = current.get() {
            choices.extend(
                projects
                    .get()
                    .into_iter()
                    .filter(|p| p.value != entry.source_project_id.to_string()),
            );
        }
        choices
    });
    let submit = move || {
        let Some(Ok(entry)) = current.get_untracked() else {
            return saving.error.set(Some(tr!("front.registry.missing")));
        };
        let Some(project) = destination(
            &into.read_untracked(),
            &projects.read_untracked(),
            entry.source_project_id,
        ) else {
            return saving
                .error
                .set(Some(tr!("front.skillsForm.error.project")));
        };
        if validate_package(&entry.package).is_err() || !checked.get_untracked() {
            return saving
                .error
                .set(Some(tr!("front.skillsForm.import.review")));
        }
        let path = format!("{ROOT}/{}/import", entry.id);
        saving.send(Method::POST, path, import(project), Some(project));
    };
    view! {
        <Form title=tr!("front.registry.local") save=tr!("front.skillsForm.common.import")
            open=open busy=saving.busy on_save=submit>
            <Field label=tr!("front.registry.id") value=value autofocus=true />
            <Select label=tr!("front.skillsForm.import.destination") choices=choices value=into titled=true />
            <p class="po-hint">{tr!("front.skillsForm.import.conflictSkip")}</p>
            {move || match current.get() {
                Some(Ok(entry)) => review(&entry.package, checked, tr!("front.skillsForm.import.review")),
                Some(Err(_)) => view! { <p role="alert">{tr!("front.registry.missing")}</p> }.into_any(),
                None if key.get().is_some() => view! { <p>{tr!("ui.loading")}</p> }.into_any(),
                None => ().into_any(),
            }}
            {move || saving.error.get().map(|message| view! { <p role="alert">{message}</p> })}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_different_explicit_project_can_receive_a_local_copy() {
        let source = Uuid::from_u128(1);
        let target = Uuid::from_u128(2);
        let projects = [
            Choice::new(source.to_string(), "A"),
            Choice::new(target.to_string(), "B"),
        ];
        for invalid in [
            String::new(),
            source.to_string(),
            Uuid::from_u128(3).to_string(),
        ] {
            assert_eq!(destination(&invalid, &projects, source), None);
        }
        assert_eq!(
            destination(&target.to_string(), &projects, source),
            Some(target)
        );
        assert_eq!(
            import(target),
            json!({"project_id":target,"conflict_strategy":"skip","local_only":true})
        );
    }
}
