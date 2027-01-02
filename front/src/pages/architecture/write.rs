//! A component written by hand, and what it needs: for what the sources do not say.

use std::collections::HashSet;

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::components::{
    ComponentKind, ComponentSeen, HeldBy, NewNeed, PlacedComponent, WrittenComponent,
};
use uuid::Uuid;

use super::{System, kind_of};
use crate::api::{self, encoded};
use crate::pages::notes::with_all;
use crate::pages::parts::{filled, sends};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, TextArea, use_notices};

/// The words between the commas, each once.
fn words(typed: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let all = typed.split(',').map(|it| it.trim().trim_start_matches('#'));
    let all = all.filter(|it| !it.is_empty() && seen.insert(it.to_lowercase()));
    all.map(str::to_string).collect()
}

/// The project that holds its code, after the rest: it is a link, and not a word of the component.
async fn held_by(id: Uuid, project: Option<Uuid>, was: Option<Uuid>) -> api::Asked<()> {
    if project == was {
        return Ok(());
    }
    let at = format!("/api/components/{id}/project");
    match project {
        Some(project_id) => api::change(Method::PUT, &at, Some(&HeldBy { project_id })).await,
        None => api::change(Method::DELETE, &at, None::<&HeldBy>).await,
    }
}

#[component]
pub fn Write(
    /// The one that is written again. None: it is new.
    was: Option<PlacedComponent>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
    /// One looks at the one that was just made.
    on_made: Callback<Option<Uuid>>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let text = |it: Option<String>| RwSignal::new(it.unwrap_or_default());
    let projects = move || here.projects.ready().unwrap_or_default();
    let its = was.as_ref().and_then(|it| it.project_name.clone());
    let its = untrack(|| {
        projects()
            .into_iter()
            .find(|it| Some(&it.name) == its.as_ref())
    });
    let was_in = its.map(|it| it.id);
    let was = was.map(|it| it.component);
    let kind = was
        .as_ref()
        .map_or(ComponentKind::Service, |it| it.component_type);
    let kind = RwSignal::new(kind.name().to_string());
    let name = text(was.as_ref().map(|it| it.name.clone()));
    let runtime = text(was.as_ref().and_then(|it| it.runtime.clone()));
    let says = text(was.as_ref().and_then(|it| it.description.clone()));
    let tags = text(was.as_ref().map(|it| it.tags.join(", ")));
    let project = text(was_in.map(|it| it.to_string()));
    let id = was.map(|it| it.id);
    let (unnamed, busy, wrong) = (
        RwSignal::new(None),
        RwSignal::new(false),
        RwSignal::new(None::<String>),
    );

    let kinds = ComponentKind::ALL.map(|it| Choice::new(it.name(), kind_of(it)));
    let kinds = kinds.to_vec();
    let choices = Signal::derive(move || {
        let all = projects().into_iter();
        let all = all.map(|it| Choice::new(it.id.to_string(), it.name));
        with_all(tr!("front.architecture.noProject"), all)
    });
    let save = move || {
        let called = filled(name);
        unnamed.set(called.is_none().then(|| tr!("front.architecture.noName")));
        let Some(called) = called else { return };
        let kind = kind.get_untracked();
        let kind = ComponentKind::ALL.into_iter().find(|it| it.name() == kind);
        let with = WrittenComponent {
            name: called.clone(),
            component_type: kind.unwrap_or(ComponentKind::Other),
            description: filled(says).unwrap_or_default(),
            runtime: filled(runtime).unwrap_or_default(),
            tags: words(&tags.read_untracked()),
        };
        let project = filled(project).and_then(|it| it.parse().ok());
        let slug = here.slug.get_untracked();
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            let written = async {
                let at = match id {
                    Some(id) => {
                        let at = format!("/api/components/{id}");
                        api::change(Method::PATCH, &at, Some(&with)).await?;
                        id
                    }
                    None => {
                        let at = format!("/api/workspaces/{}/components", encoded(&slug));
                        let new: ComponentSeen = api::write(Method::POST, &at, &with).await?;
                        new.id
                    }
                };
                // It is there: that its project could not be said is not a reason to make it twice.
                Ok::<_, api::Failure>((at, held_by(at, project, was_in).await))
            };
            match written.await {
                Ok((at, held)) => {
                    match held {
                        Ok(()) => notices.done(tr!("front.architecture.saved", name = called)),
                        Err(why) => notices.failed(why.said()),
                    }
                    on_done.try_run(());
                    if id.is_none() {
                        on_made.try_run(Some(at));
                    }
                    open.try_set(false);
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    let title = match id {
        Some(_) => tr!("front.architecture.edit"),
        None => tr!("front.architecture.new"),
    };
    view! {
        <Form title=title save=tr!("siteSkills.common.save") open=open busy=busy on_save=save>
            <Field label=tr!("front.architecture.name") value=name error=unnamed autofocus=true />
            <div class="po-form-pair">
                <Select label=tr!("front.architecture.kind") choices=kinds value=kind titled=true />
                <Field label=tr!("front.architecture.runtime") value=runtime hint="rust, postgres 17…" />
            </div>
            <Select label=tr!("front.architecture.project") choices=choices value=project titled=true />
            <TextArea label=tr!("front.architecture.says") value=says rows=2 />
            <Field label=tr!("front.architecture.tags") value=tags hint="api, public" />
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

/// What a component needs, among the others.
#[component]
pub fn Tie(
    system: System,
    /// The one that needs another.
    of: Uuid,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let its = system.all.iter().find(|it| it.component.id == of);
    let name = its.map(|it| it.component.name.clone()).unwrap_or_default();
    let tied: HashSet<Uuid> = its
        .into_iter()
        .flat_map(|it| it.dependencies.iter().map(|it| it.to_id))
        .collect();
    let others = system.all.iter().map(|it| &it.component);
    let others = others.filter(|it| it.id != of && !tied.contains(&it.id));
    let others = others.map(|it| {
        let says = format!("{} ({})", it.name, kind_of(it.component_type));
        Choice::new(it.id.to_string(), says)
    });
    let choices = with_all(tr!("front.architecture.chooseOne"), others);
    let (to, protocol) = (RwSignal::new(String::new()), RwSignal::new(String::new()));
    let required = RwSignal::new(true);
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let title = tr!("front.architecture.tieTitle", name = name);
    let save = move || {
        let Some(depends_on_id) = filled(to).and_then(|it| it.parse().ok()) else {
            wrong.set(Some(tr!("front.architecture.chooseFirst")));
            return;
        };
        let with = NewNeed {
            depends_on_id,
            protocol: filled(protocol),
            required: required.get_untracked(),
        };
        wrong.set(None);
        let said = tr!("front.architecture.tied", name = name);
        let done = move || {
            notices.done(said);
            on_done.run(());
        };
        let at = format!("/api/components/{of}/dependencies");
        sends(with, Method::POST, at, open, busy, wrong, done);
    };
    view! {
        <Form title=title save=tr!("front.architecture.tieSave") open=open busy=busy on_save=save>
            <Select label=tr!("front.architecture.needsWhich") choices=choices value=to titled=true />
            <Field label=tr!("front.architecture.protocol") value=protocol hint="http, bolt, sql…" />
            <label class="po-box"><input type="checkbox" prop:checked=required
                on:change=move |event| required.set(event_target_checked(&event)) /><span>{tr!("front.architecture.required")}</span></label>
            <p class="po-hint">{tr!("front.architecture.requiredSays")}</p>
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tags_are_the_words_between_the_commas() {
        assert_eq!(words(" api, #public,, API ,x"), ["api", "public", "x"]);
        assert!(words(" , ").is_empty());
    }
}
