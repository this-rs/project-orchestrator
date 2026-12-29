//! To write a trigger, or to write one again: the event, what it has to say, the protocol that it starts.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::deployments::DeploymentStatus;
use po_contract::events::EntityType;
use po_contract::objectives::MilestoneStatus;
use po_contract::plans::PlanStatus;
use po_contract::projects::ReleaseStatus;
use po_contract::protocols::ProtocolSeen;
use po_contract::skills::SkillStatus;
use po_contract::tasks::TaskStatus;
use po_contract::triggers::{NewTrigger, TriggerSays, TriggerSeen, WaitsFor};
use serde_json::{Map, Value};
use uuid::Uuid;

use super::at;
use crate::pages::notes::with_all;
use crate::pages::parts::{filled, sends};
use crate::reading::{Answer, Paged};
use crate::shell::{Here, listed_at};
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, Status, TextArea, things, use_notices};

/// What one can wait for, by its word on the wire.
const KINDS: [&str; 13] = [
    "task",
    "plan",
    "step",
    "milestone",
    "release",
    "deployment",
    "decision",
    "note",
    "commit",
    "project",
    "skill",
    "protocol_run",
    "alert",
];
const ACTIONS: [&str; 7] = [
    "status_changed",
    "created",
    "updated",
    "deleted",
    "linked",
    "unlinked",
    "synced",
];
/// What an event says of a state that changed.
pub const NEW_STATUS: &str = "new_status";
/// How long one that is new does not answer after it did, in seconds: what happens comes in bursts.
const COOLDOWN: &str = "60";
/// How many protocols are read at once.
const AT_ONCE: usize = 100;

/// The states that this kind of thing can come to. None that is known: one says it by hand.
fn states(kind: &str) -> Vec<Choice> {
    fn all<S: Status + ToString>() -> Vec<Choice> {
        let all = S::all().into_iter();
        all.map(|it| Choice::new(it.to_string(), it.word()))
            .collect()
    }
    match kind {
        "task" => all::<TaskStatus>(),
        "plan" => all::<PlanStatus>(),
        "milestone" => all::<MilestoneStatus>(),
        "release" => all::<ReleaseStatus>(),
        "deployment" => all::<DeploymentStatus>(),
        "skill" => all::<SkillStatus>(),
        _ => Vec::new(),
    }
}

/// The states that it waits for, in words, when all of them are known.
pub fn comes_to(waits: &WaitsFor) -> Option<Vec<String>> {
    if waits.action_pattern.as_deref() != Some(ACTIONS[0]) {
        return None;
    }
    let known = states(waits.entity_type_pattern.as_deref()?);
    let word = |value: &Value| {
        let value = value.as_str()?;
        let known = known.iter().find(|it| it.value == value);
        known.map(|it| it.label.clone())
    };
    let (_, asked) = waits.conditions().find(|(name, _)| *name == NEW_STATUS)?;
    match asked {
        Value::Array(any) => any.iter().map(word).collect(),
        one => word(one).map(|it| vec![it]),
    }
}

/// A value, as one types it: a word is a word, and what would be read as something else is quoted.
fn typed(value: &Value) -> String {
    match value.as_str() {
        Some(word) if read(word) == [value.clone()] => word.to_string(),
        _ => value.to_string(),
    }
}

/// What was typed after the sign: a value, or several between commas. `12`, `true` and `"12"` are what they are in JSON.
fn read(typed: &str) -> Vec<Value> {
    if let Ok(Value::Array(all)) = serde_json::from_str(&format!("[{typed}]")) {
        return all;
    }
    let one = |word: &str| {
        let word = word.trim();
        serde_json::from_str(word).unwrap_or_else(|_| Value::from(word))
    };
    let words = typed.split(',').filter(|it| !it.trim().is_empty());
    words.map(one).collect()
}

/// `new_status = completed, failed`: one thing that the event has to say.
pub fn line(name: &str, value: &Value) -> String {
    let says = match value {
        Value::Array(any) => any.iter().map(typed).collect::<Vec<_>>().join(", "),
        one => typed(one),
    };
    format!("{name} = {says}")
}

/// The same, from what was typed: one on each line. The line that says nothing is given back.
fn asked(typed: &str) -> Result<Map<String, Value>, String> {
    let lines = typed.lines().map(str::trim).filter(|it| !it.is_empty());
    let one = |line: &str| {
        let wrong = || line.to_string();
        let (name, says) = line.split_once('=').ok_or_else(wrong)?;
        let (name, mut all) = (name.trim(), read(says));
        let value = match all.len() {
            0 => return Err(wrong()),
            1 => all.remove(0),
            _ => Value::Array(all),
        };
        (!name.is_empty())
            .then(|| (name.to_string(), value))
            .ok_or_else(wrong)
    };
    lines.map(one).collect()
}

/// The kind, the action, or whatever it is. One that is not known here stays among the choices.
fn choices(known: &[&str], now: &str, any: String, says: fn(&str) -> String) -> Vec<Choice> {
    let own = Some(now).filter(|it| !it.is_empty() && !known.contains(it));
    let known = known.iter().copied().chain(own);
    with_all(any, known.map(|it| Choice::new(it, says(it))))
}

/// The protocol that it starts, among all those of the workspace. Two can have the same name in two projects.
#[component]
fn OfProtocol(value: RwSignal<String>) -> impl IntoView {
    let here = Here::using();
    let all: Paged<ProtocolSeen> = listed_at(AT_ONCE, vec![EntityType::Protocol], move || {
        let query = vec![("workspace_slug", here.slug.get())];
        ("/api/protocols".to_string(), query)
    });
    // One chooses among all of them, and not among the first ones.
    Effect::new(move |_| {
        if all.total().is_some_and(|total| all.ids().len() < total) {
            all.more();
        }
    });
    let choices = Signal::derive(move || {
        let several = here.projects.ready().is_some_and(|all| all.len() > 1);
        let known = all.state.with(|state| match state {
            Answer::Ready(pages) => pages.items.clone(),
            _ => Vec::new(),
        });
        let mut known: Vec<(String, Uuid)> = known
            .into_iter()
            .map(|it| {
                let project = it.heading.project_id.filter(|_| several);
                let project = project.and_then(|id| here.project_named(&id.to_string()));
                let name = match project {
                    Some(project) => format!("{} ({project})", it.heading.name),
                    None => it.heading.name,
                };
                (name, it.heading.id)
            })
            .collect();
        known.sort_by_key(|(name, _)| name.to_lowercase());
        let known = known
            .into_iter()
            .map(|(name, id)| Choice::new(id.to_string(), name));
        with_all(tr!("front.triggers.choose"), known)
    });
    view! { <Select label=tr!("nomenclature.protocols.singular") choices=choices value=value titled=true /> }
}

#[component]
pub fn Write(
    /// The one that is written again. None: it is new.
    was: Option<TriggerSeen>,
    /// The project that is looked at, by its id: the one of a new one, until one says another.
    project: String,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let text = |it: Option<String>| RwSignal::new(it.unwrap_or_default());
    let waits = was.as_ref().map(|it| it.waits_for.clone());
    // One that is new waits for what one wants most often: a task that is done.
    let (kind, action, mut says) = match &waits {
        Some(it) => (
            it.entity_type_pattern.clone(),
            it.action_pattern.clone(),
            it.conditions()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect::<Map<_, _>>(),
        ),
        None => {
            let done = Value::from(TaskStatus::Completed.to_string());
            (
                Some(KINDS[0].to_string()),
                Some(ACTIONS[0].to_string()),
                Map::from_iter([(NEW_STATUS.to_string(), done)]),
            )
        }
    };
    // A state that is known is chosen. Several, or one that is not, are among what is typed.
    let state = says.get(NEW_STATUS).and_then(Value::as_str);
    let state = state.map(str::to_string).filter(|state| {
        let known = states(kind.as_deref().unwrap_or_default());
        action.as_deref() == Some(ACTIONS[0]) && known.iter().any(|it| it.value == *state)
    });
    if state.is_some() {
        says.remove(NEW_STATUS);
    }
    let says: Vec<_> = says.iter().map(|(name, value)| line(name, value)).collect();
    let name = text(was.as_ref().map(|it| it.name.clone()));
    let (kind, action, state) = (text(kind), text(action), text(state));
    let says = text(Some(says.join("\n")));
    let protocol = text(None);
    let scope = match &was {
        Some(it) => it.project_scope.map(|it| it.to_string()),
        None => Some(project),
    };
    let scope = text(scope);
    let cooldown = was.as_ref().map(|it| it.cooldown_secs.to_string());
    let cooldown = text(cooldown.or_else(|| Some(COOLDOWN.to_string())));
    let (unnamed, unsaid, no_time) = (
        RwSignal::new(None),
        RwSignal::new(None),
        RwSignal::new(None),
    );
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));

    let kinds = choices(
        &KINDS,
        &kind.read_untracked(),
        tr!("front.triggers.anyKind"),
        things::kind_of,
    );
    let actions = choices(
        &ACTIONS,
        &action.read_untracked(),
        tr!("front.triggers.anyAction"),
        things::did,
    );
    let (kinds, actions) = (StoredValue::new(kinds), StoredValue::new(actions));
    let comes_to = Memo::new(move |_| match *action.read() == ACTIONS[0] {
        true => states(&kind.read()).len(),
        false => 0,
    });
    // A state of a task is not one of a plan.
    Effect::watch(
        move || kind.get(),
        move |kind, _, _| {
            let known = states(kind);
            if !known.iter().any(|it| it.value == *state.read_untracked()) {
                state.set(String::new());
            }
        },
        false,
    );
    let states_of = Signal::derive(move || {
        let known = states(&kind.read());
        with_all(tr!("front.triggers.anyState"), known)
    });
    let is_wide = move || kind.read().is_empty();
    let projects = Signal::derive(move || {
        let known = here.projects.ready().unwrap_or_default().into_iter();
        let known = known.map(|it| Choice::new(it.id.to_string(), it.name));
        with_all(tr!("front.triggers.everyProject"), known)
    });

    let starts = was.as_ref().map(|it| {
        let name = it.protocol_name.clone();
        let name = name.unwrap_or_else(|| tr!("front.triggers.gone"));
        view! { <p class="po-hint">{tr!("front.triggers.starts", name = name)}</p> }
    });
    let id = was.as_ref().map(|it| it.id);
    let save = move || {
        let called = filled(name);
        unnamed.set(called.is_none().then(|| tr!("front.triggers.noName")));
        let mut conditions = match asked(&says.read_untracked()) {
            Ok(all) => all,
            Err(line) => {
                unsaid.set(Some(tr!("front.triggers.wrongLine", line = line)));
                return;
            }
        };
        let seconds = match filled(cooldown) {
            Some(it) => it.parse::<u32>().ok(),
            None => Some(0),
        };
        no_time.set(
            seconds
                .is_none()
                .then(|| tr!("front.triggers.wrongSeconds")),
        );
        let (Some(name), Some(cooldown_secs)) = (called, seconds) else {
            return;
        };
        if comes_to.get_untracked() > 0
            && let Some(state) = filled(state)
        {
            conditions.insert(NEW_STATUS.to_string(), Value::from(state));
        }
        let says = TriggerSays {
            name: name.clone(),
            waits_for: WaitsFor {
                entity_type_pattern: filled(kind),
                action_pattern: filled(action),
                payload_conditions: (!conditions.is_empty()).then(|| Value::Object(conditions)),
            },
            cooldown_secs,
            project_scope: filled(scope).and_then(|it| it.parse().ok()),
        };
        let done = move |said: String| {
            move || {
                notices.done(said);
                on_done.run(());
            }
        };
        wrong.set(None);
        match id {
            Some(id) => {
                let done = done(tr!("front.triggers.saved", name = name));
                sends(says, Method::PUT, at(id), open, busy, wrong, done);
            }
            None => {
                let Some(protocol_id) = filled(protocol).and_then(|it| it.parse().ok()) else {
                    wrong.set(Some(tr!("front.triggers.noProtocol")));
                    return;
                };
                let done = done(tr!("front.triggers.made", name = name));
                let new = NewTrigger { protocol_id, says };
                let to = "/api/event-triggers".to_string();
                sends(new, Method::POST, to, open, busy, wrong, done);
            }
        }
    };
    let title = match id {
        Some(_) => tr!("front.triggers.edit"),
        None => tr!("front.triggers.new"),
    };
    view! {
        <Form title=title save=tr!("siteSkills.common.save") open=open busy=busy on_save=save>
            <Field label=tr!("front.triggers.name") value=name error=unnamed autofocus=true />
            <div class="po-form-pair">
                <Select label=tr!("front.triggers.when") choices=kinds.get_value() value=kind titled=true />
                <Select label=tr!("front.triggers.does") choices=actions.get_value() value=action titled=true />
            </div>
            <Show when=move || { comes_to.get() > 0 }>
                <Select label=tr!("front.triggers.comesTo") choices=states_of value=state titled=true />
            </Show>
            <Show when=is_wide>
                <p class="po-hint po-tone--warning">{tr!("front.triggers.wide")}</p>
            </Show>
            {match starts {
                Some(starts) => starts.into_any(),
                None => view! { <OfProtocol value=protocol /> }.into_any(),
            }}
            <div class="po-form-pair">
                <Select label=tr!("front.triggers.scope") choices=projects value=scope titled=true />
                <Field label=tr!("front.triggers.seconds") value=cooldown error=no_time />
            </div>
            <p class="po-hint">{tr!("front.triggers.secondsSays")}</p>
            <TextArea label=tr!("front.triggers.conditions") value=says error=unsaid rows=2 hint="priority = 10, 20" />
            <p class="po-hint">{tr!("front.triggers.conditionsSays")}</p>
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_is_asked_of_an_event_is_typed_as_it_is_shown() {
        for (name, value, shown) in [
            ("status", json!("completed"), "status = completed"),
            (
                "status",
                json!(["completed", "in_progress"]),
                "status = completed, in_progress",
            ),
            ("first", json!(true), "first = true"),
            ("first", json!("true"), "first = \"true\""),
            ("count", json!(12), "count = 12"),
            ("count", json!("12"), "count = \"12\""),
            ("title", json!("a, b"), "title = \"a, b\""),
            ("title", json!("a = b"), "title = a = b"),
            ("mixed", json!([1, "two", "3"]), "mixed = 1, two, \"3\""),
        ] {
            let line = line(name, &value);
            assert_eq!(line, shown);
            let read = asked(&line).unwrap();
            assert_eq!(read, Map::from_iter([(name.to_string(), value)]));
        }
    }

    #[test]
    fn a_line_that_says_nothing_is_given_back() {
        assert!(asked("\n \n").unwrap().is_empty());
        for wrong in ["completed", "= completed", "status =", "status = ,"] {
            assert_eq!(asked(&format!("a = b\n{wrong}")), Err(wrong.to_string()));
        }
    }

    #[test]
    fn the_states_of_a_kind_are_those_that_its_events_say() {
        let known = |kind| {
            let all = states(kind).into_iter();
            all.map(|it| it.value).collect::<Vec<_>>()
        };
        assert!(known("task").contains(&"completed".to_string()));
        assert!(known("plan").contains(&"approved".to_string()));
        assert!(known("commit").is_empty());
    }
}
