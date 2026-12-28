//! To make a persona, of nothing or of a part of the code, and to change how it works.

use std::str::FromStr;

use gloo_net::http::Method;
use leptos::prelude::*;
use leptos_router::hooks::use_navigate;
use po_contract::personas::{
    PersonaChange, PersonaFromCode, PersonaSeen, PersonaWritten, PersonasProposed,
};
use serde_json::json;
use uuid::Uuid;

use super::at;
use crate::api::{self, Asked};
use crate::nav::{self, Concept};
use crate::pages::parts::{filled, sends};
use crate::pages::skills::{first_of, projects};
use crate::reading::{Answer, reading};
use crate::shell::Here;
use crate::ui::{Choice, Field, Form, Select, TextArea, use_notices};
use crate::{tr, trn};

/// What a persona knows when it is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Begins {
    Nothing,
    Function,
    Files,
    Group,
}

impl Begins {
    const ALL: [Self; 4] = [Self::Nothing, Self::Function, Self::Files, Self::Group];

    fn key(self) -> &'static str {
        match self {
            Self::Nothing => "nothing",
            Self::Function => "function",
            Self::Files => "files",
            Self::Group => "group",
        }
    }

    fn of(key: &str) -> Self {
        let it = Self::ALL.into_iter().find(|it| it.key() == key);
        it.unwrap_or(Self::Nothing)
    }

    fn word(self) -> String {
        match self {
            Self::Nothing => tr!("siteSkills.personaBuilder.modes.manual.label"),
            Self::Function => tr!("siteSkills.personaBuilder.modes.entryPoint.label"),
            Self::Files => tr!("siteSkills.personaBuilder.modes.filePattern.label"),
            Self::Group => tr!("siteSkills.personaBuilder.modes.community.label"),
        }
    }

    fn means(self) -> String {
        match self {
            Self::Nothing => tr!("siteSkills.personaBuilder.modes.manual.description"),
            Self::Function => tr!("siteSkills.personaBuilder.modes.entryPoint.description"),
            Self::Files => tr!("siteSkills.personaBuilder.modes.filePattern.description"),
            Self::Group => tr!("siteSkills.personaBuilder.modes.community.description"),
        }
    }
}

/// How far the calls of a function are followed.
const DEPTHS: std::ops::RangeInclusive<usize> = 1..=10;

#[component]
pub fn Write(project: String, open: RwSignal<bool>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let project = first_of(here, project);
    let from = RwSignal::new(Begins::Nothing.key().to_string());
    let is_from = move |it: Begins| Begins::of(&from.read()) == it;
    let text = || RwSignal::new(String::new());
    let (name, description, function, files, group) = (text(), text(), text(), text(), text());
    let depth = RwSignal::new("3".to_string());
    let [no_name, no_function, no_depth, no_files, no_group] =
        [(); 5].map(|()| RwSignal::new(None::<String>));
    let busy = RwSignal::new(false);
    let go = StoredValue::new_local(use_navigate());

    // Of the code, a persona is of its project. Of nothing, it can be of all of them.
    let of_projects = projects(here);
    let owners = Signal::derive(move || {
        let every = Choice::new("", tr!("front.personas.everyProject"));
        let every = is_from(Begins::Nothing).then_some(every);
        of_projects
            .get()
            .into_iter()
            .chain(every)
            .collect::<Vec<_>>()
    });
    Effect::new(move |_| {
        if !is_from(Begins::Nothing) && project.read().is_empty() {
            project.set(first_of(here, String::new()).get_untracked());
        }
    });

    let proposed = reading(move || {
        let project = project.get();
        let is_asked = is_from(Begins::Group) && !project.is_empty();
        async move {
            if !is_asked {
                return Ok(PersonasProposed { proposals: vec![] });
            }
            let at = format!("/api/personas/detect?project_id={}", api::encoded(&project));
            api::write(Method::POST, &at, &json!({})).await
        }
    });
    let groups = Signal::derive(move || {
        let proposals = proposed.ready().map(|it| it.proposals).unwrap_or_default();
        let named = |it: po_contract::personas::PersonaProposed| {
            let files = trn!(
                "siteSkills.nouns.file.one",
                "siteSkills.nouns.file.other",
                it.file_count
            );
            Choice::new(
                it.community_id.to_string(),
                format!("{} · {files}", it.suggested_name),
            )
        };
        proposals.into_iter().map(named).collect::<Vec<_>>()
    });
    let chosen = Memo::new(move |_| {
        let id: i64 = group.read().parse().ok()?;
        let proposals = proposed.ready()?.proposals;
        proposals.into_iter().find(|it| it.community_id == id)
    });
    // The first group is chosen, and gives its name to a persona that has none of its own.
    Effect::new(move |_| {
        let known = groups.read();
        if !known.iter().any(|it| it.value == *group.read_untracked()) {
            group.set(known.first().map(|it| it.value.clone()).unwrap_or_default());
        }
    });
    Effect::new(move |before: Option<Option<String>>| {
        let suggested = chosen.get().map(|it| it.suggested_name);
        let before = before.flatten().unwrap_or_default();
        if let Some(suggested) = &suggested
            && *name.read_untracked() == before
        {
            name.set(suggested.clone());
        }
        suggested
    });

    let save = move || {
        let from = Begins::of(&from.read_untracked());
        let of: Option<Uuid> = project.read_untracked().parse().ok();
        let required = || Some(tr!("forms.error.required"));
        let (function, files, group) = (filled(function), filled(files), chosen.get_untracked());
        let depth: Option<usize> = depth.read_untracked().trim().parse().ok();
        let depth = depth.filter(|depth| DEPTHS.contains(depth));
        let name = filled(name);
        if name.is_none() {
            no_name.set(Some(tr!("forms.error.name")));
        }
        match from {
            Begins::Function if function.is_none() => no_function.set(required()),
            Begins::Function if depth.is_none() => no_depth.set(required()),
            Begins::Files if files.is_none() => no_files.set(required()),
            Begins::Group if group.is_none() => no_group.set(required()),
            _ => {}
        }
        let is_wrong = |error: RwSignal<Option<String>>| error.read_untracked().is_some();
        let Some(name) = name else { return };
        if [no_function, no_depth, no_files, no_group]
            .into_iter()
            .any(is_wrong)
        {
            return;
        }
        // Of the code, it says of which part when one says nothing.
        let of_what = match from {
            Begins::Nothing => None,
            Begins::Function => function.clone(),
            Begins::Files => files.clone(),
            Begins::Group => group.as_ref().map(|it| it.suggested_name.clone()),
        };
        let of_what = of_what.map(|it| format!("{} · {it}", from.word()));
        let description = filled(description).or(of_what).unwrap_or_default();
        let done = tr!(
            "siteSkills.personaBuilder.toast.created",
            name = name.clone()
        );
        let slug = here.slug.get_untracked();
        busy.set(true);
        leptos::task::spawn_local(async move {
            let made: Asked<PersonaSeen> = match (from, of) {
                (Begins::Nothing, project_id) => {
                    let new = PersonaWritten {
                        project_id,
                        name,
                        description,
                    };
                    api::write(Method::POST, "/api/personas", &new).await
                }
                (_, None) => {
                    no_name.try_set(Some(tr!("forms.error.project")));
                    busy.try_set(false);
                    return;
                }
                (_, Some(project_id)) => {
                    let is = |it: Begins| from == it;
                    let new = PersonaFromCode {
                        project_id,
                        name,
                        description,
                        depth: depth.filter(|_| is(Begins::Function)),
                        entry_function: function.filter(|_| is(Begins::Function)),
                        file_pattern: files.filter(|_| is(Begins::Files)),
                        community_id: group
                            .filter(|_| is(Begins::Group))
                            .map(|it| it.community_id),
                    };
                    api::write(Method::POST, "/api/personas/auto-build", &new).await
                }
            };
            match made {
                Ok(it) => {
                    notices.done(done);
                    let page = Concept::Personas.one_at(&slug, &it.heading.id.to_string());
                    go.try_with_value(|go| go(nav::within(&page), Default::default()));
                    open.try_set(false);
                }
                Err(why) => {
                    no_name.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };

    let ways = Begins::ALL
        .map(|it| Choice::new(it.key(), it.word()))
        .to_vec();
    let samples = move || {
        let it = chosen.get()?;
        let left = it.file_count.saturating_sub(it.sample_files.len());
        let more = (left > 0).then(|| tr!("siteSkills.common.more", count = left));
        Some(view! { <p class="po-hint"><code>{it.sample_files.join("  ")}</code>" "{more}</p> })
    };
    let begins = move || {
        match Begins::of(&from.read()) {
        Begins::Nothing => ().into_any(),
        Begins::Function => view! {
            <Field label=tr!("siteSkills.personaBuilder.entryFunction") hint=tr!("siteSkills.personaBuilder.entryFunctionPlaceholder")
                value=function error=no_function />
            <Field label=tr!("siteSkills.personaBuilder.traversalDepth") kind="number" value=depth error=no_depth />
        }
        .into_any(),
        Begins::Files => view! {
            <Field label=tr!("siteSkills.personaBuilder.globPattern") hint=tr!("siteSkills.personaBuilder.globPlaceholder")
                value=files error=no_files />
        }
        .into_any(),
        Begins::Group => view! {
            {move || match proposed.get() {
                Answer::Waiting => view! { <p class="po-hint" aria-busy="true">"…"</p> }.into_any(),
                Answer::Failed(why) => view! { <p class="vw-champ-erreur" role="alert">{why.said()}</p> }.into_any(),
                Answer::Ready(it) if it.proposals.is_empty() => {
                    view! { <p class="po-hint">{tr!("front.personas.noGroup")}</p> }.into_any()
                }
                Answer::Ready(_) => view! {
                    <Select label=tr!("front.personas.group") choices=groups value=group titled=true />
                    {samples}
                }
                .into_any(),
            }}
            {move || no_group.get().map(|says| view! { <p class="vw-champ-erreur" role="alert">{says}</p> })}
        }
        .into_any(),
    }
    };
    // What was wrong of one way says nothing of another.
    Effect::new(move |_| {
        from.track();
        group.track();
        for error in [no_function, no_depth, no_files, no_group] {
            error.set(None);
        }
    });
    view! {
        <Form title=tr!("siteSkills.personaBuilder.createTitle") save=tr!("siteSkills.personaBuilder.createButton") open=open busy=busy on_save=save>
            <Select label=tr!("front.personas.knowsFirst") choices=ways value=from titled=true />
            <p class="po-hint">{move || Begins::of(&from.read()).means()}</p>
            <Select label=tr!("forms.field.project") choices=owners value=project titled=true />
            {begins}
            <Field label=tr!("forms.field.name") hint=tr!("siteSkills.personaBuilder.namePlaceholder") value=name error=no_name autofocus=true />
            <TextArea label=tr!("siteSkills.personaBuilder.descriptionField") hint=tr!("siteSkills.personaBuilder.descriptionPlaceholder") value=description />
        </Form>
    }
}

/// What a field says of how it works: something, or nothing, and then what is usual.
fn told<T: FromStr>(field: RwSignal<String>, holds: fn(&T) -> bool) -> Result<Option<T>, String> {
    read(&field.read_untracked(), holds).ok_or_else(|| tr!("forms.error.positive"))
}

/// None: it does not read.
fn read<T: FromStr>(typed: &str, holds: fn(&T) -> bool) -> Option<Option<T>> {
    match typed.trim() {
        "" => Some(None),
        typed => typed.parse().ok().filter(holds).map(Some),
    }
}

/// Only what one changed is sent: an agent may have changed the rest. What one empties goes back to what is usual.
#[component]
pub fn Rewrite(persona: PersonaSeen, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let id = persona.heading.id;
    let field = |was: Option<String>| RwSignal::new(was.unwrap_or_default());
    let name = field(Some(persona.heading.name.clone()));
    let description = field(persona.heading.description.clone());
    let model = field(persona.model_preference.clone());
    let complexity = field(persona.complexity_default.clone());
    let timeout = field(persona.timeout_secs.map(|it| it.to_string()));
    let cost = field(persona.max_cost_usd.map(|it| it.to_string()));
    let prompt = field(persona.system_prompt_override.clone());
    let [no_name, no_timeout, no_cost] = [(); 3].map(|()| RwSignal::new(None::<String>));
    let busy = RwSignal::new(false);
    let save = move || {
        let timeout = told::<u64>(timeout, |it| *it > 0);
        let cost = told::<f64>(cost, |it| it.is_finite() && *it > 0.0);
        let name = filled(name).ok_or_else(|| tr!("forms.error.name"));
        no_timeout.set(timeout.as_ref().err().cloned());
        no_cost.set(cost.as_ref().err().cloned());
        no_name.set(name.as_ref().err().cloned());
        let (Ok(timeout), Ok(cost), Ok(name)) = (timeout, cost, name) else {
            return;
        };
        let was = &persona;
        let said = |now: Option<String>, was: &Option<String>| (now != *was).then_some(now);
        let description = filled(description).unwrap_or_default();
        let change = PersonaChange {
            name: Some(name).filter(|it| *it != was.heading.name),
            description: Some(description)
                .filter(|it| *it != was.heading.description.clone().unwrap_or_default()),
            status: None,
            complexity_default: said(filled(complexity), &was.complexity_default),
            timeout_secs: (timeout != was.timeout_secs).then_some(timeout),
            max_cost_usd: (cost != was.max_cost_usd).then_some(cost),
            model_preference: said(filled(model), &was.model_preference),
            system_prompt_override: said(filled(prompt), &was.system_prompt_override),
        };
        if change == PersonaChange::default() {
            return open.set(false);
        }
        sends(
            change,
            Method::PUT,
            at(id),
            open,
            busy,
            no_name,
            move || {
                on_done.try_run(());
                notices.done(tr!("siteSkills.personaDetail.saved"));
            },
        );
    };
    let complexities = vec![
        Choice::new("", tr!("forms.persona.complexityAuto")),
        Choice::new("simple", tr!("forms.persona.complexitySimple")),
        Choice::new("complex", tr!("forms.persona.complexityComplex")),
        Choice::new("creative", tr!("forms.persona.complexityCreative")),
    ];
    view! {
        <Form title=tr!("siteSkills.personaDetail.editTitle") save=tr!("siteSkills.common.save") open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.name") value=name error=no_name autofocus=true />
            <TextArea label=tr!("forms.field.description") value=description />
            <div class="po-form-pair">
                <Field label=tr!("forms.persona.modelPreference") hint=tr!("forms.placeholder.modelPreference") value=model />
                <Select label=tr!("forms.persona.defaultComplexity") choices=complexities value=complexity titled=true />
                <Field label=tr!("forms.persona.timeout") value=timeout error=no_timeout />
                <Field label=tr!("forms.persona.maxCost") value=cost error=no_cost />
            </div>
            <TextArea label=tr!("forms.persona.systemPrompt") hint=tr!("forms.persona.systemPromptPlaceholder") value=prompt rows=6 />
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_emptied_goes_back_to_what_is_usual_and_what_does_not_read_is_refused() {
        let positive = |typed: &str| read::<f64>(typed, |it| *it > 0.0);
        assert_eq!(positive("  "), Some(None));
        assert_eq!(positive(" 2.5 "), Some(Some(2.5)));
        assert_eq!(positive("0"), None);
        assert_eq!(positive("two"), None);
    }

    #[test]
    fn a_way_is_found_by_its_key() {
        for way in Begins::ALL {
            assert_eq!(Begins::of(way.key()), way);
        }
        assert_eq!(Begins::of(""), Begins::Nothing);
    }
}
