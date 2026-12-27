//! Project role overrides and the server's model catalog. These three PUTs
//! replace entire documents, so retain every field outside the edited keys.
use std::collections::BTreeMap;

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::{
    settings::{Role, Roles},
    workspaces::ProjectSeen,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{rows, save_button, show};
use crate::api::{self, encoded};
use crate::reading::reading;
use crate::shell::all_of;
use crate::tr;
use crate::ui::{Choice, Facts, Field, Form, Row, Section, Select, use_notices};

const ALIASES: &str = "/api/chat/model-aliases";
const POLICY: &str = "/api/chat/model-policy";
const RULES: [&str; 7] = [
    "chat",
    "runner.simple",
    "runner.complex",
    "runner.creative",
    "runner.retry",
    "utility.feature_graph",
    "utility.compaction",
];

type Extra = BTreeMap<String, Value>;

// The task picker only reads an alias name. The editor must retain its
// provider and model, even when the provider is no longer listed.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct Alias {
    alias: String,
    provider: String,
    model: String,
    #[serde(flatten)]
    extra: Extra,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct Caps {
    per_task_usd: Option<f64>,
    per_run_usd: Option<f64>,
    per_task_tokens: Option<u64>,
    per_run_tokens: Option<u64>,
    #[serde(flatten)]
    extra: Extra,
}

#[derive(Clone, PartialEq, Serialize, Deserialize)]
struct Policy {
    mode: String,
    rules: BTreeMap<String, String>,
    fallback: Vec<String>,
    caps: Caps,
    #[serde(flatten)]
    extra: Extra,
}

async fn verified(at: &str, before: Value, wanted: Value) -> Result<(), String> {
    // These routes do not implement If-Match. Catch stale forms before
    // sending and independently verify the persisted document afterwards.
    let get = || async { api::get::<Value>(at).await.map_err(|e| e.said()) };
    if get().await? != before {
        return Err(tr!("front.catalogPolicy.stale"));
    }
    let written = api::write::<Value>(Method::PUT, at, &wanted)
        .await
        .map_err(|e| e.said())?;
    if get().await? != wanted || written != wanted {
        return Err(tr!("front.catalogPolicy.unverified"));
    }
    Ok(())
}

#[component]
fn Replace(
    title: String,
    open: RwSignal<bool>,
    at: String,
    before: Value,
    draft: impl Fn() -> Result<Value, String> + Send + 'static,
    done: Callback<()>,
    children: Children,
) -> impl IntoView {
    let (busy, error) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let notices = use_notices();
    let save = move || {
        let wanted = match draft() {
            Ok(body) => body,
            Err(why) => {
                error.set(Some(why));
                return;
            }
        };
        error.set(None);
        busy.set(true);
        let (at, before) = (at.clone(), before.clone());
        leptos::task::spawn_local(async move {
            let result = verified(&at, before, wanted).await;
            busy.try_set(false);
            match result {
                Ok(()) => {
                    open.try_set(false);
                    done.try_run(());
                    notices.done(tr!("front.catalog.saved"));
                }
                Err(why) => {
                    error.try_set(Some(why));
                }
            }
        });
    };
    view! {
        <Form title=title save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
            {children()}
            {move || error.get().map(|why| view! { <p role="alert" class="vw-champ-erreur">{why}</p> })}
        </Form>
    }
}

#[component]
pub(super) fn CatalogPolicy() -> impl IntoView {
    let projects = reading(|| all_of::<ProjectSeen>("/api/projects", &[]));
    let aliases = reading(|| api::get::<Vec<Alias>>(ALIASES));
    let policy = reading(|| api::get::<Policy>(POLICY));
    view! {
        {show(aliases, move |list| view! {
            <Aliases list=list done=Callback::new(move |()| aliases.again()) />
        }.into_any())}
        {show(policy, move |data| view! {
            <Rules data=data done=Callback::new(move |()| policy.again()) />
        }.into_any())}
        <Section title=tr!("front.catalogPolicy.project") says=tr!("front.settings.consent")>
            {show(projects, move |list| view! { <Projects list=list /> }.into_any())}
        </Section>
    }
}

#[component]
fn Aliases(list: Vec<Alias>, done: Callback<()>) -> impl IntoView {
    let open = RwSignal::new(false);
    let at = RwSignal::new(list.len());
    let add = list.len();
    let entries = list.clone().into_iter().enumerate().collect();
    view! {
        <Section title=tr!("front.catalogPolicy.aliases")
            action=ViewFnOnce::from(move || view! {
                <button type="button" class="vw-bouton vw-bouton--petit"
                    on:click=move |_| { at.set(add); open.set(true); }>{tr!("front.catalogPolicy.add")}</button>
            })>
            {rows(entries, move |(index, item)| view! {
                <Row title=item.alias says=format!("{} · {}", item.provider, item.model)
                    menu=ViewFnOnce::from(move || view! {
                        <button type="button" class="vw-bouton vw-bouton--petit"
                            on:click=move |_| { at.set(index); open.set(true); }>{tr!("projects.common.edit")}</button>
                    }) />
            })}
            {move || open.get().then(|| view! {
                <AliasEdit list=list.clone() index=at.get() open=open done=done />
            })}
        </Section>
    }
}

#[component]
fn AliasEdit(
    list: Vec<Alias>,
    index: usize,
    open: RwSignal<bool>,
    done: Callback<()>,
) -> impl IntoView {
    let found = list.get(index);
    let editing = found.is_some();
    let alias = field(found.map(|it| &it.alias));
    let provider = field(found.map(|it| &it.provider));
    let model = field(found.map(|it| &it.model));
    let remove = RwSignal::new(false);
    let before = json!(list);
    let draft = move || {
        let mut next = list.clone();
        if editing && remove.get_untracked() {
            next.remove(index);
        } else {
            let name = alias.get_untracked().trim().to_owned();
            let provider = provider.get_untracked().trim().to_owned();
            let model = model.get_untracked().trim().to_owned();
            if name.is_empty()
                || provider.is_empty()
                || model.is_empty()
                || list
                    .iter()
                    .enumerate()
                    .any(|(i, a)| i != index && a.alias == name)
            {
                return Err(tr!("front.catalogPolicy.invalidAlias"));
            }
            let item = Alias {
                alias: name,
                provider,
                model,
                extra: list.get(index).map(|a| a.extra.clone()).unwrap_or_default(),
            };
            if editing {
                next[index] = item;
            } else {
                next.push(item);
            }
        }
        Ok(json!(next))
    };
    view! {
        <Replace title=tr!("providers.run.modelAlias") open=open at=ALIASES.to_string() before=before draft=draft done=done>
            <Field label=tr!("providers.run.modelAlias") value=alias autofocus=true />
            <Field label=tr!("front.settings.id") value=provider />
            <Field label=tr!("front.catalog.model") value=model />
            {editing.then(|| view! {
                <label><input type="checkbox" prop:checked=remove on:change=move |e| remove.set(event_target_checked(&e)) />
                    {tr!("front.catalogPolicy.remove")}
                </label>
            })}
        </Replace>
    }
}

fn field(text: Option<&String>) -> RwSignal<String> {
    RwSignal::new(text.cloned().unwrap_or_default())
}

fn cap<T: std::str::FromStr>(input: &str) -> Result<Option<T>, String> {
    let text = input.trim();
    if text.is_empty() {
        Ok(None)
    } else {
        text.parse()
            .map(Some)
            .map_err(|_| tr!("front.catalogPolicy.invalidCaps"))
    }
}

fn usd(input: &str) -> Result<Option<f64>, String> {
    let amount = cap::<f64>(input)?;
    if amount.is_some_and(|v| v < 0.0 || !v.is_finite()) {
        return Err(tr!("front.catalogPolicy.invalidCaps"));
    }
    Ok(amount)
}

fn number(n: Option<impl ToString>) -> RwSignal<String> {
    RwSignal::new(n.map(|it| it.to_string()).unwrap_or_default())
}

fn modes() -> Vec<Choice> {
    vec![
        Choice::new("off", tr!("front.ops.disabled")),
        Choice::new("shadow", tr!("front.catalogPolicy.shadow")),
        Choice::new("enforce", tr!("front.catalogPolicy.enforce")),
    ]
}

#[component]
fn Rules(data: Policy, done: Callback<()>) -> impl IntoView {
    let open = RwSignal::new(false);
    let mode = modes()
        .into_iter()
        .find(|it| it.value == data.mode)
        .map_or_else(|| data.mode.clone(), |it| it.label);
    let mut facts = vec![(tr!("front.catalogPolicy.mode"), mode.into_any())];
    for (role, alias) in &data.rules {
        facts.push((role.clone(), alias.clone().into_any()));
    }
    if !data.fallback.is_empty() {
        facts.push((
            tr!("front.catalogPolicy.fallback"),
            data.fallback.join(" → ").into_any(),
        ));
    }
    view! {
        <Section title=tr!("front.catalogPolicy.policy")
            action=ViewFnOnce::from(move || save_button(open))>
            <Facts items=facts />
            {move || open.get().then(|| view! { <PolicyEdit data=data.clone() open=open done=done /> })}
        </Section>
    }
}

#[component]
fn PolicyEdit(data: Policy, open: RwSignal<bool>, done: Callback<()>) -> impl IntoView {
    let mut choices = modes();
    if !choices.iter().any(|c| c.value == data.mode) {
        choices.push(Choice::new(&data.mode, &data.mode));
    }
    let mode = RwSignal::new(data.mode.clone());
    let rules = RULES.map(|key| (key, field(data.rules.get(key))));
    let fallback = RwSignal::new(data.fallback.join(", "));
    let task_usd = number(data.caps.per_task_usd);
    let run_usd = number(data.caps.per_run_usd);
    let task_tokens = number(data.caps.per_task_tokens);
    let run_tokens = number(data.caps.per_run_tokens);
    let before = json!(data);
    let draft = move || {
        let mut next = data.clone();
        next.mode = mode.get_untracked();
        for (key, value) in rules {
            let name = value.get_untracked();
            if name.trim().is_empty() {
                next.rules.remove(key);
            } else {
                next.rules.insert(key.into(), name.trim().to_owned());
            }
        }
        next.fallback = fallback
            .get_untracked()
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .collect();
        next.caps.per_task_usd = usd(&task_usd.get_untracked())?;
        next.caps.per_run_usd = usd(&run_usd.get_untracked())?;
        next.caps.per_task_tokens = cap(&task_tokens.get_untracked())?;
        next.caps.per_run_tokens = cap(&run_tokens.get_untracked())?;
        Ok(json!(next))
    };
    view! {
        <Replace title=tr!("front.catalogPolicy.policy") open=open at=POLICY.to_string() before=before draft=draft done=done>
            <Select label=tr!("front.catalogPolicy.mode") value=mode choices=choices titled=true />
            <p class="po-hint">{tr!("front.catalogPolicy.ruleHint")}</p>
            {rules.into_iter().map(|(key, value)| view! { <Field label=key value=value /> }).collect_view()}
            <Field label=tr!("front.catalogPolicy.fallback") value=fallback />
            <p class="po-hint">{tr!("front.catalogPolicy.capHint")}</p>
            <Field label=tr!("front.catalogPolicy.taskUsd") value=task_usd />
            <Field label=tr!("front.catalogPolicy.runUsd") value=run_usd />
            <Field label=tr!("front.catalogPolicy.taskTokens") value=task_tokens />
            <Field label=tr!("front.catalogPolicy.runTokens") value=run_tokens />
        </Replace>
    }
}

#[derive(Clone, PartialEq)]
struct ProjectRoles {
    raw: Value,
    roles: Roles,
}

async fn read_roles(at: String) -> api::Asked<ProjectRoles> {
    let raw = api::get::<Value>(&at).await?;
    let roles =
        serde_json::from_value(raw.clone()).map_err(|_| api::Failure::Unreadable { what: at })?;
    Ok(ProjectRoles { raw, roles })
}

#[component]
fn Projects(list: Vec<ProjectSeen>) -> impl IntoView {
    let slug = RwSignal::new(String::new());
    let mut choices = vec![Choice::new("", tr!("forms.field.project"))];
    for p in list {
        choices.push(Choice::new(
            p.slug.clone(),
            format!("{} · {}", p.name, p.slug),
        ));
    }
    view! {
        <Select label=tr!("forms.field.project") choices=choices value=slug titled=true />
        {move || {
            let key = slug.get();
            (!key.is_empty()).then(|| {
                // A new project owns a fresh reading and editor. Neither
                // can send a stale project's values to the current slug.
                let at = format!("/api/projects/{}/llm-roles", encoded(&key));
                let url = at.clone();
                let roles = reading(move || read_roles(url.clone()));
                show(roles, move |data| view! {
                    <Overrides data=data at=at.clone() done=Callback::new(move |()| roles.again()) />
                }.into_any())
            })
        }}
    }
}

fn summary(role: &Option<Role>) -> String {
    let Some(target) = role else {
        return tr!("providers.run.modelAliasInherit");
    };
    let mut label = target.provider.clone();
    if let Some(model) = &target.model {
        label.push_str(&format!(" · {} {model}", tr!("front.catalog.model")));
    }
    if let Some(alias) = &target.alias {
        label.push_str(&format!(" · {} {alias}", tr!("providers.run.modelAlias")));
    }
    label
}

#[component]
fn Overrides(data: ProjectRoles, at: String, done: Callback<()>) -> impl IntoView {
    let open = RwSignal::new(false);
    let facts = vec![
        (
            tr!("front.settings.pilot"),
            summary(&data.roles.pilot).into_any(),
        ),
        (
            tr!("front.settings.executor"),
            summary(&data.roles.executor).into_any(),
        ),
    ];
    view! {
        <Facts items=facts />
        {save_button(open)}
        {move || open.get().then(|| view! {
            <RoleEdit at=at.clone() data=data.clone() open=open done=done />
        })}
    }
}

#[derive(Clone, Copy)]
struct Target {
    provider: RwSignal<String>,
    model: RwSignal<String>,
    alias: RwSignal<String>,
}

impl Target {
    fn new(role: Option<&Role>) -> Self {
        Self {
            provider: field(role.map(|r| &r.provider)),
            model: field(role.and_then(|r| r.model.as_ref())),
            alias: field(role.and_then(|r| r.alias.as_ref())),
        }
    }

    fn fields(self, title: String) -> impl IntoView {
        view! {
            <fieldset>
                <legend>{title}</legend>
                <Field label=tr!("front.settings.id") value=self.provider />
                <Field label=tr!("front.catalog.model") value=self.model />
                <Field label=tr!("providers.run.modelAlias") value=self.alias />
            </fieldset>
        }
    }

    fn apply(self, document: &mut Value, key: &str) -> Result<(), String> {
        let provider = self.provider.get_untracked();
        let model = self.model.get_untracked();
        let alias = self.alias.get_untracked();
        let target = role(provider.trim(), model.trim(), alias.trim())
            .map_err(|()| tr!("front.catalogPolicy.roleHint"))?;
        set_role(document, key, target);
        Ok(())
    }
}

fn role(provider: &str, model: &str, alias: &str) -> Result<Option<Role>, ()> {
    if provider.is_empty() {
        return (model.is_empty() && alias.is_empty())
            .then_some(None)
            .ok_or(());
    }
    if !model.is_empty() && !alias.is_empty() {
        return Err(());
    }
    Ok(Some(Role {
        provider: provider.into(),
        model: (!model.is_empty()).then(|| model.into()),
        alias: (!alias.is_empty()).then(|| alias.into()),
    }))
}

fn set_role(body: &mut Value, key: &str, role: Option<Role>) {
    if let Some(role) = role {
        let target = &mut body[key];
        if let Some(object) = target.as_object_mut() {
            object.remove("alias");
            object.remove("model");
        }
        target["provider"] = Value::String(role.provider);
        if let Some(model) = role.model {
            target["model"] = Value::String(model);
        }
        if let Some(alias) = role.alias {
            target["alias"] = Value::String(alias);
        }
    } else if let Some(object) = body.as_object_mut() {
        object.remove(key);
    }
}

#[component]
fn RoleEdit(
    at: String,
    data: ProjectRoles,
    open: RwSignal<bool>,
    done: Callback<()>,
) -> impl IntoView {
    let pilot = Target::new(data.roles.pilot.as_ref());
    let executor = Target::new(data.roles.executor.as_ref());
    let before = data.raw.clone();
    let draft = move || {
        let mut next = data.raw.clone();
        pilot.apply(&mut next, "pilot")?;
        executor.apply(&mut next, "executor")?;
        Ok(next)
    };
    view! {
        <Replace title=tr!("front.catalogPolicy.project") open=open at=at before=before draft=draft done=done>
            <p class="po-hint">{tr!("front.catalogPolicy.roleHint")}</p>
            {pilot.fields(tr!("front.settings.pilot"))}
            {executor.fields(tr!("front.settings.executor"))}
        </Replace>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_a_pin_preserves_unknown_fields_and_other_roles() {
        let mut doc = json!({
            "pilot":{"provider":"offline","alias":"legacy","future":42},
            "executor":{"provider":"missing","model":"offline"},
            "future":{"provider":"unknown"}
        });
        let before = doc.clone();
        set_role(&mut doc, "pilot", role("online", "v2", "").unwrap());
        assert_eq!(
            doc["pilot"],
            json!({"provider":"online","model":"v2","future":42})
        );
        set_role(&mut doc, "pilot", role("", "", "").unwrap());
        assert!(doc.get("pilot").is_none());
        assert_eq!(doc["executor"], before["executor"]);
        assert_eq!(doc["future"], before["future"]);
        assert!(role("local", "model", "alias").is_err());
        assert!(role("", "", "alias").is_err());
    }

    #[test]
    fn changing_mode_preserves_unknown_rules_caps_and_alias_metadata() {
        let before = json!({
            "mode":"shadow", "rules":{"future.kind":"unknown"}, "extra":true,
            "fallback":["b","a"],
            "caps":{"per_task_usd":null,"per_run_usd":0.0,"per_task_tokens":42,
                    "per_run_tokens":null,"future":800}
        });
        let mut policy: Policy = serde_json::from_value(before.clone()).unwrap();
        policy.mode = "off".into();
        let mut expected = before;
        expected["mode"] = json!("off");
        assert_eq!(json!(policy), expected);
        let doc = json!([{"alias":"a","provider":"p","model":"v1","future":true}]);
        let names: Vec<Alias> = serde_json::from_value(doc.clone()).unwrap();
        assert_eq!(json!(names), doc);
    }
}
