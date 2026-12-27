//! Resources and components owned by a workspace. The public API returns the
//! type's Rust spelling, while the two forms send the snake_case spelling.
use gloo_net::http::Method;
use leptos::prelude::*;
use serde::{Deserialize, Deserializer, Serialize};
use uuid::Uuid;

use super::parts::{AddButton, Nothing, filled};
use crate::api;
use crate::reading::{Answer, Reading, reading};
use crate::tr;
use crate::ui::{
    Choice, Fact, Field, Form, Row, Rows, RowsToCome, Section, Select, TextArea, TryAgain,
    use_notices,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Resource,
    Component,
}

impl Kind {
    fn path(self) -> &'static str {
        match self {
            Self::Resource => "resources",
            Self::Component => "components",
        }
    }

    fn collection(self, slug: &str) -> String {
        format!("/api/workspaces/{}/{}", api::encoded(slug), self.path())
    }

    fn add(self) -> String {
        match self {
            Self::Resource => tr!("workspaceAssets.addResource"),
            Self::Component => tr!("workspaceAssets.addComponent"),
        }
    }

    fn choices(self) -> Vec<Choice> {
        let options = match self {
            Self::Resource => [
                (
                    "api_contract",
                    tr!("workspaceAssets.resourceType.api_contract"),
                ),
                ("protobuf", tr!("workspaceAssets.resourceType.protobuf")),
                (
                    "graphql_schema",
                    tr!("workspaceAssets.resourceType.graphql_schema"),
                ),
                (
                    "json_schema",
                    tr!("workspaceAssets.resourceType.json_schema"),
                ),
                (
                    "database_schema",
                    tr!("workspaceAssets.resourceType.database_schema"),
                ),
                (
                    "shared_types",
                    tr!("workspaceAssets.resourceType.shared_types"),
                ),
                ("config", tr!("workspaceAssets.resourceType.config")),
                (
                    "documentation",
                    tr!("workspaceAssets.resourceType.documentation"),
                ),
            ],
            Self::Component => [
                ("service", tr!("workspaceAssets.componentType.service")),
                ("frontend", tr!("workspaceAssets.componentType.frontend")),
                ("worker", tr!("workspaceAssets.componentType.worker")),
                ("database", tr!("workspaceAssets.componentType.database")),
                (
                    "message_queue",
                    tr!("workspaceAssets.componentType.message_queue"),
                ),
                ("cache", tr!("workspaceAssets.componentType.cache")),
                ("gateway", tr!("workspaceAssets.componentType.gateway")),
                ("external", tr!("workspaceAssets.componentType.external")),
            ],
        };
        options
            .into_iter()
            .chain([("other", tr!("forms.other"))])
            .map(|(value, label)| Choice::new(value, label))
            .collect()
    }
}

// Read "ApiContract" and "MessageQueue" as "api_contract" and "message_queue".
// Comparing the values also catches an unrecognised resource type stored as Other.
fn type_key<'de, D: Deserializer<'de>>(input: D) -> Result<String, D::Error> {
    let value = String::deserialize(input)?;
    let mut key = String::new();
    for letter in value.chars() {
        if letter.is_ascii_uppercase() && !key.is_empty() {
            key.push('_');
        }
        key.push(letter.to_ascii_lowercase());
    }
    Ok(key)
}

// A missing optional string comes back as null in the POST and "" in an
// Obrain GET (src/obrain/workspace.rs). Keep non-empty values exact.
fn optional_text<'de, D: Deserializer<'de>>(input: D) -> Result<Option<String>, D::Error> {
    Ok(Option::<String>::deserialize(input)?.filter(|s| !s.is_empty()))
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(untagged)]
enum Details {
    Resource {
        #[serde(deserialize_with = "type_key")]
        resource_type: String,
        file_path: String,
        #[serde(
            default,
            deserialize_with = "optional_text",
            skip_serializing_if = "Option::is_none"
        )]
        url: Option<String>,
        #[serde(
            default,
            deserialize_with = "optional_text",
            skip_serializing_if = "Option::is_none"
        )]
        format: Option<String>,
        #[serde(
            default,
            deserialize_with = "optional_text",
            skip_serializing_if = "Option::is_none"
        )]
        version: Option<String>,
    },
    Component {
        #[serde(deserialize_with = "type_key")]
        component_type: String,
        #[serde(
            default,
            deserialize_with = "optional_text",
            skip_serializing_if = "Option::is_none"
        )]
        runtime: Option<String>,
        tags: Vec<String>,
    },
}

/// The fields edited here. The server supplies metadata and config by default.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
struct Values {
    name: String,
    #[serde(
        default,
        deserialize_with = "optional_text",
        skip_serializing_if = "Option::is_none"
    )]
    description: Option<String>,
    #[serde(flatten)]
    details: Details,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
struct Saved {
    id: Uuid,
    workspace_id: Uuid,
    project_id: Option<Uuid>,
    #[serde(flatten)]
    values: Values,
}

fn component_tags(input: &str) -> Vec<String> {
    input
        .split(',')
        .map(str::trim)
        .filter(|tag| !tag.is_empty())
        .map(str::to_owned)
        .collect()
}

fn verified(values: &Values, created: &Saved, read: &Saved, listed: &[Saved]) -> bool {
    let mut found = listed.iter().filter(|row| row.id == created.id);
    created.project_id.is_none()
        && &created.values == values
        && read == created
        && found.next() == Some(read)
        && found.next().is_none()
}

fn row(saved: Saved, kind: Kind) -> impl IntoView {
    let Values {
        name,
        description,
        details,
    } = saved.values;
    let (key, facts) = match details {
        Details::Resource {
            resource_type,
            file_path,
            format,
            version,
            url,
        } => (
            resource_type,
            vec![
                format,
                version.map(|v| format!("v{v}")),
                Some(file_path),
                url,
            ],
        ),
        Details::Component {
            component_type,
            runtime,
            tags,
        } => {
            let tags = tags
                .into_iter()
                .map(|tag| format!("#{tag}"))
                .collect::<Vec<_>>()
                .join(" ");
            (
                component_type,
                vec![runtime, (!tags.is_empty()).then_some(tags)],
            )
        }
    };
    let label = kind
        .choices()
        .into_iter()
        .find(|it| it.value == key)
        .map(|it| it.label)
        .unwrap_or(key);
    view! {
        <Row title=name says=description.unwrap_or_default() facts=ViewFnOnce::from(move || view! {
            <Fact says=label />
            {facts.into_iter().flatten().map(|text| view! { <Fact says=text /> }).collect_view()}
        }) />
    }
}

/// Each form is mounted anew when opened. It keeps its values on validation
/// errors and on HTTP refusals, and never retries a POST during a read.
#[component]
pub fn WorkspaceAssets(slug: String) -> impl IntoView {
    view! {
        <Group kind=Kind::Resource at=Kind::Resource.collection(&slug) />
        <Group kind=Kind::Component at=Kind::Component.collection(&slug) />
    }
}

#[component]
fn Group(kind: Kind, at: String) -> impl IntoView {
    let (title, empty) = match kind {
        Kind::Resource => (
            tr!("workspaceAssets.resources"),
            tr!("workspaceAssets.noResources"),
        ),
        Kind::Component => (
            tr!("workspaceAssets.components"),
            tr!("workspaceAssets.noComponents"),
        ),
    };
    let at = StoredValue::new(at);
    let list = reading(move || {
        let at = at.get_value();
        async move { api::get::<Vec<Saved>>(&at).await }
    });
    let count = Signal::derive(move || {
        list.state.with(|state| match state {
            Answer::Ready(all) => Some(all.len()),
            _ => None,
        })
    });
    let open = RwSignal::new(false);
    let busy = RwSignal::new(false);
    let add = move || {
        view! {
            <Show when=move || count.get().is_some() && !busy.get()>
                <AddButton says=kind.add() on_press=move || open.set(true) />
            </Show>
        }
    };
    let label = title.clone();
    let rows = move || {
        match list.get() {
        Answer::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
        Answer::Failed(why) => {
            let again = Callback::new(move |()| list.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Answer::Ready(all) if all.is_empty() => view! { <Nothing says=empty.clone() /> }.into_any(),
        Answer::Ready(all) => view! {
            <Rows label=label.clone()>{all.into_iter().map(|it| row(it, kind)).collect_view()}</Rows>
        }.into_any(),
    }
    };
    view! {
        <Section title=title count=count action=ViewFnOnce::from(add)>{rows}</Section>
        {move || open.get().then(|| view! { <Write kind=kind at=at.get_value() list=list open=open busy=busy /> })}
    }
}

#[component]
fn Write(
    kind: Kind,
    at: String,
    list: Reading<Vec<Saved>>,
    open: RwSignal<bool>,
    busy: RwSignal<bool>,
) -> impl IntoView {
    let notices = use_notices();
    let new = || RwSignal::new(String::new());
    let (name, description, path, url, format, version, runtime, tags) =
        (new(), new(), new(), new(), new(), new(), new(), new());
    let (default, hint) = match kind {
        Kind::Resource => ("other", tr!("workspaceAssets.placeholder.resourceName")),
        Kind::Component => ("service", tr!("workspaceAssets.placeholder.componentName")),
    };
    let selected = RwSignal::new(default.to_string());
    let (name_error, path_error, failure) = (
        RwSignal::new(None),
        RwSignal::new(None),
        RwSignal::new(None::<String>),
    );
    let save = move || {
        failure.set(None);
        let name = filled(name);
        let path = filled(path);
        if name.is_none() {
            name_error.set(Some(tr!("forms.error.name")));
        }
        let key = selected.get_untracked();
        let details = match kind {
            Kind::Resource => {
                let Some(file_path) = path else {
                    return path_error.set(Some(tr!("workspaceAssets.filePathRequired")));
                };
                Details::Resource {
                    resource_type: key,
                    file_path,
                    url: filled(url),
                    format: filled(format),
                    version: filled(version),
                }
            }
            Kind::Component => Details::Component {
                component_type: key,
                runtime: filled(runtime),
                tags: component_tags(&tags.read_untracked()),
            },
        };
        let Some(name) = name else { return };
        let values = Values {
            name,
            description: filled(description),
            details,
        };
        let at = at.clone();
        busy.set(true);
        leptos::task::spawn_local(async move {
            let created = api::write::<Saved>(Method::POST, &at, &values).await;
            if busy.is_disposed() {
                return;
            }
            match created {
                Ok(created) => {
                    // Once the server accepted the write, never offer a second submit
                    // to retry a failed verification.
                    open.set(false);
                    let one = format!("/api/{}/{}", kind.path(), created.id);
                    let read = api::get::<Saved>(&one).await;
                    let listed = api::get::<Vec<Saved>>(&at).await;
                    if busy.is_disposed() {
                        return;
                    }
                    let matched = matches!((&read, &listed),
                        (Ok(item), Ok(all)) if verified(&values, &created, item, all));
                    list.state.set(match listed {
                        Ok(all) => Answer::Ready(all),
                        Err(why) => Answer::Failed(why),
                    });
                    if matched {
                        notices.done(match kind {
                            Kind::Resource => tr!("workspaceAssets.resourceAdded"),
                            Kind::Component => tr!("workspaceAssets.componentAdded"),
                        });
                    } else {
                        notices.but(tr!("workspaceAssets.unverified"));
                    }
                }
                Err(why @ api::Failure::Refused { .. }) => {
                    if failure.is_disposed() {
                        notices.failed(why.said());
                    } else {
                        failure.set(Some(why.said()));
                    }
                }
                Err(_) => {
                    open.set(false);
                    notices.but(tr!("workspaceAssets.unverified"));
                    list.again();
                }
            }
            busy.try_set(false);
        });
    };
    let specific = match kind {
        Kind::Resource => view! {
            <Field label=tr!("workspaceAssets.filePath") value=path error=path_error />
            <div class="po-form-pair">
                <Field label=tr!("workspaceAssets.url") value=url />
                <Field label=tr!("workspaceAssets.format") value=format hint=tr!("workspaceAssets.placeholder.format") />
            </div>
            <Field label=tr!("forms.field.version") value=version />
        }.into_any(),
        Kind::Component => view! {
            <Field label=tr!("workspaceAssets.runtime") value=runtime hint=tr!("workspaceAssets.placeholder.runtime") />
            <Field label=tr!("forms.field.tags") value=tags hint=tr!("forms.placeholder.tags") />
        }.into_any(),
    };
    view! {
        <Form title=kind.add() save=tr!("ui.create") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.name") value=name error=name_error autofocus=true hint=hint />
            <Select label=tr!("forms.field.type") choices=kind.choices() value=selected titled=true />
            {specific}
            <TextArea label=tr!("forms.field.description") value=description rows=2 hint=tr!("forms.placeholder.optionalDescription") />
            {move || failure.get().map(|why| view! { <p role="alert" class="vw-champ-erreur">{why}</p> })}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json, to_value};

    const ID: &str = "11111111-1111-4111-8111-111111111111";
    const WORKSPACE: &str = "22222222-2222-4222-8222-222222222222";

    #[test]
    fn resources_preserve_each_form_field_and_read_the_servers_type() {
        let written = Values {
            name: "Contracts".into(),
            description: Some("For this-harness".into()),
            details: Details::Resource {
                resource_type: "api_contract".into(),
                file_path: "spec/api.yml".into(),
                url: Some("https://example.invalid/spec".into()),
                format: Some("yaml".into()),
                version: Some("1.0".into()),
            },
        };
        let request = json!({
            "name":"Contracts","resource_type":"api_contract","file_path":"spec/api.yml",
            "url":"https://example.invalid/spec","format":"yaml","version":"1.0",
            "description":"For this-harness"
        });
        assert_eq!(to_value(&written).unwrap(), request);
        let mut reply = request;
        reply["resource_type"] = json!("ApiContract");
        reply["id"] = json!(ID);
        reply["workspace_id"] = json!(WORKSPACE);
        reply["project_id"] = json!(null);
        reply["metadata"] = json!(null);
        let saved: Saved = from_value(reply.clone()).unwrap();
        assert!(verified(
            &written,
            &saved,
            &saved,
            std::slice::from_ref(&saved)
        ));
        reply["resource_type"] = json!("Other");
        let fallback: Saved = from_value(reply).unwrap();
        assert!(!verified(
            &written,
            &fallback,
            &fallback,
            std::slice::from_ref(&fallback)
        ));
    }

    #[test]
    fn components_omit_blank_options_and_keep_ordered_tags_like_react() {
        let written = Values {
            name: "Queue".into(),
            description: None,
            details: Details::Component {
                component_type: "message_queue".into(),
                runtime: None,
                tags: component_tags(" this, , #jobs , this, "),
            },
        };
        assert_eq!(
            to_value(&written).unwrap(),
            json!({
                "name":"Queue", "component_type":"message_queue", "tags":["this", "#jobs", "this"]
            })
        );
        let saved: Saved = from_value(json!({
            "id":ID,"workspace_id":WORKSPACE,"name":"Queue","description":null,
            "component_type":"MessageQueue","runtime":null,"config":null,"tags":["this","#jobs","this"]
        })).unwrap();
        assert_eq!(saved.values, written);
        assert!(component_tags(" ,, ").is_empty());
    }

    #[test]
    fn verification_requires_one_matching_entry_in_the_workspace() {
        let saved: Saved = from_value(json!({
            "id":ID, "workspace_id":WORKSPACE, "name":"Service", "component_type":"Service",
            "description":"Orchestrator", "runtime":"rust", "tags":[]
        }))
        .unwrap();
        let matches = |read: &Saved, list: &[Saved]| verified(&saved.values, &saved, read, list);
        let listed = std::slice::from_ref(&saved);
        assert!(matches(&saved, listed));
        assert!(!matches(&saved, &[]));
        assert!(!matches(&saved, &[saved.clone(), saved.clone()]));
        let mut different = saved.clone();
        different.workspace_id = Uuid::nil();
        assert!(!matches(&different, listed));
        assert!(!matches(&saved, &[different]));
        let mut changed = saved.clone();
        changed.values.description = None;
        assert!(!matches(&changed, listed));
    }

    #[test]
    fn omitted_text_is_empty_on_obrain_reads_without_changing_the_request() {
        for (request, blanks) in [
            (
                json!({"name":"Schema","resource_type":"json_schema","file_path":"spec.json"}),
                json!({"description":"","url":"","format":"","version":""}),
            ),
            (
                json!({"name":"Service","component_type":"service","tags":[]}),
                json!({"runtime":"","description":""}),
            ),
        ] {
            let values: Values = from_value(request.clone()).unwrap();
            let mut answer = request.clone();
            answer["id"] = json!(ID);
            answer["workspace_id"] = json!(WORKSPACE);
            let created: Saved = from_value(answer.clone()).unwrap();
            for (field, value) in blanks.as_object().unwrap() {
                answer[field] = value.clone();
            }
            let read: Saved = from_value(answer).unwrap();
            assert!(verified(
                &values,
                &created,
                &read,
                std::slice::from_ref(&read)
            ));
            assert_eq!(to_value(&read.values).unwrap(), request);
        }
    }

    #[test]
    fn workspace_path_encodes_the_slug_as_one_segment() {
        assert_eq!(
            Kind::Resource.collection("a/b ?"),
            "/api/workspaces/a%2Fb%20%3F/resources"
        );
        assert_eq!(
            Kind::Component.collection("this"),
            "/api/workspaces/this/components"
        );
    }
}
