//! To write a protocol, step by step, and to change what it is called and when it starts.

use gloo_net::http::Method;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::catalog::{NewInProject, Rename};
use po_contract::protocols::{NewProtocol, ProtocolChange, ProtocolSeen, TriggerMode, TriggerWhen};
use uuid::Uuid;

use super::{after, at, every, mode};
use crate::api;
use crate::nav::{self, Concept};
use crate::pages::parts::{filled, sends};
use crate::pages::skills::{first_of, projects};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, TextArea, use_notices};

/// What happens in PO that a protocol can wait for.
const EVENTS: [&str; 2] = ["post_sync", "post_import"];
const SCHEDULES: [&str; 3] = ["hourly", "daily", "weekly"];

/// When it starts, as one chooses it.
#[derive(Clone, Copy)]
struct Starts {
    mode: RwSignal<String>,
    event: RwSignal<String>,
    schedule: RwSignal<String>,
    /// What was told, with what the form does not show.
    was: StoredValue<TriggerWhen>,
}

impl Starts {
    fn new(mode: TriggerMode, when: Option<TriggerWhen>) -> Self {
        let when = when.unwrap_or_default();
        let event = when.events.first().cloned();
        Self {
            mode: RwSignal::new(mode.to_string()),
            event: RwSignal::new(event.unwrap_or_else(|| EVENTS[0].to_string())),
            schedule: RwSignal::new(when.schedule.clone().unwrap_or_else(|| "daily".into())),
            was: StoredValue::new(when),
        }
    }

    fn mode(self) -> TriggerMode {
        self.mode.read().parse().unwrap_or_default()
    }

    /// What is to be told: None when nothing makes it start.
    fn when(self) -> Option<TriggerWhen> {
        let mode = untrack(|| self.mode());
        let (event, schedule) = (self.event.get_untracked(), self.schedule.get_untracked());
        chosen(mode, self.was.get_value(), event, schedule)
    }
}

/// What makes it start in this mode. The other events that it waited for stay, and so does what this mode does not listen to:
/// it is there when one comes back.
fn chosen(
    mode: TriggerMode,
    mut when: TriggerWhen,
    event: String,
    schedule: String,
) -> Option<TriggerWhen> {
    if mode == TriggerMode::Manual {
        return None;
    }
    if mode.listens_to_events() {
        match when.events.first_mut() {
            Some(first) => *first = event,
            None => when.events.push(event),
        }
        let mut known = std::collections::HashSet::new();
        when.events.retain(|event| known.insert(event.clone()));
    }
    if mode.is_scheduled() {
        when.schedule = Some(schedule);
    }
    Some(when)
}

#[component]
fn WhenItStarts(starts: Starts) -> impl IntoView {
    let modes = [
        TriggerMode::Manual,
        TriggerMode::Event,
        TriggerMode::Scheduled,
        TriggerMode::Auto,
    ];
    let modes = modes.map(|it| Choice::new(it.to_string(), mode(it).1));
    // One that is not known here stays among the choices: an agent may wait for something of its own.
    let own = |known: &[&str], now: String, says: fn(&str) -> String| {
        let own = (!known.contains(&&*now)).then(|| Choice::new(now.clone(), says(&now)));
        let known = known.iter().map(|it| Choice::new(*it, says(it)));
        known.chain(own).collect::<Vec<_>>()
    };
    let events = StoredValue::new(own(&EVENTS, starts.event.get_untracked(), after));
    let schedules = StoredValue::new(own(&SCHEDULES, starts.schedule.get_untracked(), every));
    let means = move || match starts.mode() {
        TriggerMode::Manual => tr!("front.protocols.starts.manual"),
        TriggerMode::Event => tr!("front.protocols.starts.event"),
        TriggerMode::Scheduled => tr!("front.protocols.starts.scheduled"),
        TriggerMode::Auto => tr!("front.protocols.starts.auto"),
    };
    view! {
        <Select label=tr!("front.protocols.starts.label") choices=modes.to_vec() value=starts.mode titled=true />
        <p class="po-hint">{means}</p>
        <Show when=move || starts.mode().listens_to_events()>
            <Select label=tr!("front.protocols.starts.after") choices=events.get_value() value=starts.event titled=true />
        </Show>
        <Show when=move || starts.mode().is_scheduled()>
            <Select label=tr!("front.protocols.starts.every") choices=schedules.get_value() value=starts.schedule titled=true />
        </Show>
    }
}

/// The steps that were typed, one on each line.
fn steps(typed: &str) -> Vec<String> {
    let lines = typed.lines().map(str::trim);
    lines
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect()
}

#[component]
pub fn Write(project: String, open: RwSignal<bool>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let project = first_of(here, project);
    let text = || RwSignal::new(String::new());
    let (name, description, typed) = (text(), text(), text());
    let [no_name, no_steps] = [(); 2].map(|()| RwSignal::new(None::<String>));
    let busy = RwSignal::new(false);
    let starts = Starts::new(TriggerMode::Manual, None);
    let go = StoredValue::new_local(use_navigate());
    let save = move || {
        let named = filled(name);
        if named.is_none() {
            no_name.set(Some(tr!("forms.error.name")));
        }
        // The projects of a workspace that one has just come to are not known yet.
        let Ok(project_id) = project.read_untracked().parse() else {
            return no_name.set(Some(tr!("forms.error.project")));
        };
        let fields = Rename {
            name: named.clone().unwrap_or_default(),
            description: filled(description).unwrap_or_default(),
        };
        let of = NewInProject { project_id, fields };
        let new = NewProtocol::of_steps(of, steps(&typed.read_untracked()));
        if new.is_none() {
            no_steps.set(Some(tr!("front.protocols.stepsWrong")));
        }
        let (Some(name), Some(mut new)) = (named, new) else {
            return;
        };
        new.trigger_mode = untrack(|| starts.mode());
        new.trigger_config = starts.when();
        let slug = here.slug.get_untracked();
        busy.set(true);
        leptos::task::spawn_local(async move {
            let made: api::Asked<ProtocolSeen> =
                api::write(Method::POST, "/api/protocols", &new).await;
            match made {
                Ok(it) => {
                    notices.done(tr!("front.protocols.created", name = name));
                    open.try_set(false);
                    let page = Concept::Protocols.one_at(&slug, &it.heading.id.to_string());
                    go.try_with_value(|go| go(nav::within(&page), Default::default()));
                }
                Err(why) => {
                    no_name.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    view! {
        <Form title=tr!("front.protocols.new") save=tr!("ui.create") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.name") value=name error=no_name autofocus=true />
            <TextArea label=tr!("forms.field.description") value=description rows=2 />
            <Select label=tr!("forms.field.project") choices=projects(here) value=project titled=true />
            <TextArea label=tr!("front.protocols.steps") hint=tr!("front.protocols.stepsExample") value=typed error=no_steps rows=5 />
            <p class="po-hint">{tr!("front.protocols.stepsHint")}</p>
            <WhenItStarts starts=starts />
        </Form>
    }
}

/// Only what one changed is sent: an agent may have changed the rest.
#[component]
pub fn Rewrite(
    protocol: ProtocolSeen,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let id: Uuid = protocol.heading.id;
    let was_said = protocol.heading.description.clone().unwrap_or_default();
    let name = RwSignal::new(protocol.heading.name.clone());
    let description = RwSignal::new(was_said.clone());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let starts = Starts::new(protocol.trigger_mode, protocol.trigger_config.clone());
    let save = move || {
        let Some(name) = filled(name) else {
            return wrong.set(Some(tr!("forms.error.name")));
        };
        let description = filled(description).unwrap_or_default();
        let (mode, when) = (untrack(|| starts.mode()), starts.when());
        let other = |when: &TriggerWhen| Some(when) != protocol.trigger_config.as_ref();
        let change = ProtocolChange {
            name: Some(name).filter(|it| *it != protocol.heading.name),
            description: Some(description).filter(|it| *it != was_said),
            trigger_mode: Some(mode).filter(|it| *it != protocol.trigger_mode),
            trigger_config: when.filter(other),
        };
        if change == ProtocolChange::default() {
            return open.set(false);
        }
        sends(change, Method::PUT, at(id), open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("front.protocols.saved"));
        });
    };
    view! {
        <Form title=tr!("front.protocols.edit") save=tr!("siteSkills.common.save") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.name") value=name error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.description") value=description />
            <WhenItStarts starts=starts />
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_line_that_says_something_is_a_step() {
        assert_eq!(steps(" build \n\n test\n"), ["build", "test"]);
        assert!(steps(" \n").is_empty());
    }

    #[test]
    fn what_the_form_does_not_show_stays_told() {
        let was = TriggerWhen {
            events: vec!["post_sync".into(), "of_mine".into()],
            schedule: Some("weekly".into()),
            conditions: vec!["when it rains".into()],
        };
        let choose = |mode, event: &str| chosen(mode, was.clone(), event.into(), "daily".into());
        assert_eq!(choose(TriggerMode::Manual, "post_sync"), None);
        let event = choose(TriggerMode::Event, "post_import").unwrap();
        assert_eq!(event.events, ["post_import", "of_mine"]);
        assert_eq!(event.schedule.as_deref(), Some("weekly"));
        assert_eq!(event.conditions, was.conditions);
        let scheduled = choose(TriggerMode::Scheduled, "post_import").unwrap();
        assert_eq!(scheduled.events, was.events);
        assert_eq!(scheduled.schedule.as_deref(), Some("daily"));
        // The one that is chosen was there already: it is told once.
        let twice = choose(TriggerMode::Event, "of_mine").unwrap();
        assert_eq!(twice.events, ["of_mine"]);
    }
}
