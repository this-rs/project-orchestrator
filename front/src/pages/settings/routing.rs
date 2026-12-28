//! Provider routing defaults. The selected destination can differ from the
//! source of the effective policy, especially for a project's first edit.
use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::{settings::Role, workspaces::ProjectSeen};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{filled, show};
use crate::api::{self, encoded};
use crate::reading::{Answer, Reading, reading};
use crate::shell::all_of;
use crate::tr;
use crate::ui::{Choice, Facts, Field, Form, Section, Select, use_notices};

const GLOBAL: &str = "/api/chat/routing";

#[derive(Clone, Copy, PartialEq, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Scope {
    Default,
    Global,
    Project,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
struct Effective {
    scope: Scope,
    #[serde(flatten)]
    policy: Policy,
}

// These are full PUTs. Keep additions from newer servers, including those
// inside the primary target. Only the response's scope is read-only.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
struct Policy {
    mode: String,
    stage: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    primary: Option<Primary>,
    exploration_epsilon: f64,
    cost_weight: f64,
    latency_weight: f64,
    quota_weight: f64,
    demote_after: u32,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
struct Primary {
    #[serde(flatten)]
    role: Role,
    #[serde(flatten)]
    extra: Map<String, Value>,
}

fn modes() -> Vec<Choice> {
    vec![
        Choice::new("primary", tr!("front.routingForm.primary")),
        Choice::new("executors_only", tr!("front.routingForm.executors")),
        Choice::new("full", tr!("front.routingForm.full")),
    ]
}

fn stages() -> Vec<Choice> {
    vec![
        Choice::new("shadow", tr!("front.routingForm.shadow")),
        Choice::new("advisory", tr!("front.routingForm.advisory")),
        Choice::new("auto", tr!("front.routingForm.auto")),
    ]
}

fn label(choices: Vec<Choice>, value: &str) -> String {
    choices
        .into_iter()
        .find(|it| it.value == value)
        .map_or_else(|| value.to_owned(), |it| it.label)
}

#[component]
pub(super) fn Routing() -> impl IntoView {
    let projects = reading(|| async {
        all_of::<ProjectSeen>(
            "/api/projects",
            &[("sort_by", Some("name")), ("sort_order", Some("asc"))],
        )
        .await
    });
    let selected = RwSignal::new(String::new());
    view! {
        <Section title=tr!("front.routingForm.title")>
            <div data-routing="">
                {show(projects, move |list| {
                    let mut choices = vec![Choice::new("", tr!("front.settings.server"))];
                    for project in list {
                        let name = format!("{} · {}", project.name, project.slug);
                        choices.push(Choice::new(project.slug, name));
                    }
                    view! {
                        <Select label=tr!("siteKnowledge.note.scope") choices=choices value=selected titled=true />
                    }.into_any()
                })}
                {move || view! { <ForScope slug=selected.get() /> }}
            </div>
        </Section>
    }
}

fn endpoint(slug: &str) -> String {
    if slug.is_empty() {
        GLOBAL.into()
    } else {
        format!("/api/projects/{}/routing", encoded(slug))
    }
}

#[component]
fn ForScope(slug: String) -> impl IntoView {
    // Each selection owns a separate reading so that a late response from
    // the previous project can never populate this form.
    let path = endpoint(&slug);
    let read = reading(move || {
        let path = path.clone();
        async move { api::get::<Effective>(&path).await }
    });
    show(read, move |current| {
        let slug = slug.clone();
        let project = !slug.is_empty();
        let can_reset = project && current.scope == Scope::Project;
        let (source, origin) = match current.scope {
            Scope::Default => ("default", tr!("forms.default")),
            Scope::Global if project => ("global", tr!("front.routingForm.inherited")),
            Scope::Global => ("global", tr!("front.settings.server")),
            Scope::Project => ("project", tr!("front.routingForm.override")),
        };
        let open = RwSignal::new(false);
        let reset = RwSignal::new(false);
        let policy = &current.policy;
        let facts = vec![
            (tr!("siteKnowledge.note.scope"), origin.into_any()),
            (
                tr!("front.routingForm.mode"),
                label(modes(), &policy.mode).into_any(),
            ),
            (
                tr!("front.routingForm.stage"),
                label(stages(), &policy.stage).into_any(),
            ),
        ];
        let project_slug = slug.clone();
        let mode = policy.mode.clone();
        let stage = policy.stage.clone();
        view! {
            <div data-routing-project=project_slug data-routing-scope=source
                data-routing-mode=mode data-routing-stage=stage>
                <Facts items=facts />
                <button class="vw-bouton vw-bouton--petit" type="button" on:click=move |_| {
                    reset.set(false);
                    open.set(true);
                }>{tr!("projects.common.edit")}</button>
                {can_reset.then(|| view! {
                    <button class="vw-bouton vw-bouton--petit" type="button" on:click=move |_| {
                        reset.set(true);
                        open.set(true);
                    }>{tr!("front.routingForm.reset")}</button>
                })}
                {move || open.get().then(|| view! {
                    <Edit open=open reset=reset.get_untracked() slug=slug.clone()
                        before=current.clone() read=read />
                })}
            </div>
        }
        .into_any()
    })
}

#[derive(Clone, Copy)]
struct Draft {
    mode: RwSignal<String>,
    stage: RwSignal<String>,
    provider: RwSignal<String>,
    model: RwSignal<String>,
    alias: RwSignal<String>,
    epsilon: RwSignal<String>,
    cost: RwSignal<String>,
    latency: RwSignal<String>,
    quota: RwSignal<String>,
    demote: RwSignal<String>,
}

impl Draft {
    fn from(policy: &Policy) -> Self {
        let primary = policy.primary.as_ref().map(|p| &p.role);
        Self {
            mode: RwSignal::new(if policy.mode == "mixed" {
                "executors_only".into()
            } else {
                policy.mode.clone()
            }),
            stage: RwSignal::new(policy.stage.clone()),
            provider: RwSignal::new(primary.map(|p| p.provider.clone()).unwrap_or_default()),
            model: RwSignal::new(primary.and_then(|p| p.model.clone()).unwrap_or_default()),
            alias: RwSignal::new(primary.and_then(|p| p.alias.clone()).unwrap_or_default()),
            epsilon: RwSignal::new(policy.exploration_epsilon.to_string()),
            cost: RwSignal::new(policy.cost_weight.to_string()),
            latency: RwSignal::new(policy.latency_weight.to_string()),
            quota: RwSignal::new(policy.quota_weight.to_string()),
            demote: RwSignal::new(policy.demote_after.to_string()),
        }
    }

    fn policy(self, mut policy: Policy) -> Result<Policy, String> {
        policy.mode = self.mode.get_untracked();
        policy.stage = self.stage.get_untracked();
        if !modes().iter().any(|it| it.value == policy.mode)
            || !stages().iter().any(|it| it.value == policy.stage)
        {
            return Err(tr!("forms.error.required"));
        }
        policy.primary = match (
            filled(self.provider),
            filled(self.model),
            filled(self.alias),
        ) {
            (None, None, None) => None,
            (None, _, _) | (_, Some(_), Some(_)) => return Err(tr!("front.routingForm.target")),
            (Some(provider), model, alias) => Some(Primary {
                role: Role {
                    provider,
                    model,
                    alias,
                },
                extra: policy.primary.map(|p| p.extra).unwrap_or_default(),
            }),
        };
        let invalid = || tr!("front.routingForm.invalid");
        let weight = |field: RwSignal<String>, max: f64| {
            field
                .read_untracked()
                .trim()
                .replace(',', ".")
                .parse::<f64>()
                .ok()
                .filter(|value| (0.0..=max).contains(value))
                .ok_or_else(invalid)
        };
        policy.exploration_epsilon = weight(self.epsilon, 0.25)?;
        policy.cost_weight = weight(self.cost, 1.0)?;
        policy.latency_weight = weight(self.latency, 1.0)?;
        policy.quota_weight = weight(self.quota, 1.0)?;
        policy.demote_after = self
            .demote
            .read_untracked()
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|number| *number >= 5)
            .ok_or_else(invalid)?;
        Ok(policy)
    }
}

// There is no If-Match on these routes. Catch a stale form before replacing
// the whole document, then compare the persisted result with the intended one.
async fn apply(
    path: &str,
    before: &Effective,
    policy: Option<Policy>,
) -> api::Asked<(Effective, Option<String>)> {
    let latest = api::get::<Effective>(path).await?;
    if latest != *before {
        return Ok((latest, Some(tr!("front.routingForm.stale"))));
    }
    let expected = match policy {
        Some(policy) => {
            api::change(Method::PUT, path, Some(&policy)).await?;
            Effective {
                scope: if path == GLOBAL {
                    Scope::Global
                } else {
                    Scope::Project
                },
                policy,
            }
        }
        None => {
            api::change(Method::DELETE, path, None::<&()>).await?;
            api::get::<Effective>(GLOBAL).await?
        }
    };
    let actual = api::get::<Effective>(path).await?;
    let warning = (actual != expected).then(|| tr!("front.routingForm.unconfirmed"));
    Ok((actual, warning))
}

#[component]
fn Edit(
    open: RwSignal<bool>,
    reset: bool,
    slug: String,
    before: Effective,
    read: Reading<Effective>,
) -> impl IntoView {
    let draft = Draft::from(&before.policy);
    let notices = use_notices();
    let busy = RwSignal::new(false);
    let error = RwSignal::new(None::<String>);
    let path = endpoint(&slug);
    let name = if slug.is_empty() {
        tr!("front.settings.server")
    } else {
        slug
    };
    let save = move || {
        let policy = if reset {
            None
        } else {
            match draft.policy(before.policy.clone()) {
                Ok(policy) => Some(policy),
                Err(why) => return error.set(Some(why)),
            }
        };
        let (path, before) = (path.clone(), before.clone());
        busy.set(true);
        error.set(None);
        leptos::task::spawn_local(async move {
            let result = apply(&path, &before, policy).await;
            busy.try_set(false);
            match result {
                Ok((actual, warning)) => {
                    open.try_set(false);
                    read.state.try_set(Answer::Ready(actual));
                    if let Some(why) = warning {
                        notices.but(why);
                    } else {
                        notices.done(tr!("front.catalog.saved"));
                    }
                }
                Err(why) => {
                    error.try_set(Some(why.said()));
                }
            }
        });
    };
    let action = if reset {
        tr!("front.routingForm.reset")
    } else {
        tr!("siteKnowledge.note.save")
    };
    view! {
        <Form title=tr!("front.routingForm.title") save=action open=open busy=busy on_save=save>
            <strong>{name}</strong>
            {if reset {
                view! { <p>{tr!("front.routingForm.confirm")}</p> }.into_any()
            } else {
                view! {
                    <Select label=tr!("front.routingForm.mode") choices=modes() value=draft.mode titled=true />
                    <Select label=tr!("front.routingForm.stage") choices=stages() value=draft.stage titled=true />
                    <Field label=tr!("front.settings.id") value=draft.provider />
                    <Field label=tr!("front.catalog.model") value=draft.model />
                    <Field label=tr!("providers.run.modelAlias") value=draft.alias />
                    <p class="po-hint">{tr!("front.routingForm.target")}</p>
                    <Field label=tr!("front.routingForm.epsilon") hint="0 – 0.25" value=draft.epsilon />
                    <Field label=tr!("front.routingForm.cost") hint="0 – 1" value=draft.cost />
                    <Field label=tr!("front.routingForm.latency") hint="0 – 1" value=draft.latency />
                    <Field label=tr!("front.routingForm.quota") hint="0 – 1" value=draft.quota />
                    <Field label=tr!("front.routingForm.demote") kind="number" hint="≥ 5" value=draft.demote />
                }.into_any()
            }}
            {move || error.get().map(|why| view! { <p role="alert">{why}</p> })}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_the_scope_is_read_only() {
        let mut wire = json!({
            "scope": "global", "mode": "full", "stage": "shadow",
            "primary": {"provider": "fixture", "alias": "deep", "future": {"k": true}},
            "exploration_epsilon": 0.1, "cost_weight": 0.3, "latency_weight": 0.1,
            "quota_weight": 0.2, "demote_after": 15, "future": [1,2,3]
        });
        let effective: Effective = serde_json::from_value(wire.clone()).unwrap();
        wire.as_object_mut().unwrap().remove("scope");
        assert_eq!(serde_json::to_value(effective.policy).unwrap(), wire);
    }
}
