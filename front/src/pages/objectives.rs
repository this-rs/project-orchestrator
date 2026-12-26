use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::events::EntityType;
use po_contract::projects::{
    CreateMilestoneRequest, MilestoneSeen, MilestoneStatus, UpdateMilestoneRequest,
};
use uuid::Uuid;

use super::parts::{AddButton, Due, Nothing, a_day, day_of, filled, sends, the_day_said};
use super::plans::{Done, how_far, of_it};
use crate::api::{self, with_query};
use crate::live;
use crate::nav::Concept;
use crate::reading::{Known, Reading, reading};
use crate::shell::{Here, PageOf};
use crate::tr;
use crate::ui::{
    Action, Each, Field, Form, Row, RowMenu, Rows, Section, StatusChoice, TextArea, use_notices,
    words,
};

impl Known for MilestoneSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

fn at(id: Uuid) -> String {
    format!("/api/milestones/{id}")
}

/// What comes first: what goes on, by its date, then what has none, then what is over, the last first.
fn in_order(all: &mut [MilestoneSeen]) {
    all.sort_by_key(|it| {
        let over = it.status.is_over();
        let when = match over {
            true => -it.closed_at.map_or(i64::MIN + 1, |at| at.timestamp()),
            false => it.target_date.map_or(i64::MAX, |at| at.timestamp()),
        };
        (over, when, it.created_at)
    });
}

/// The objectives of a project, on its page.
#[component]
pub fn ObjectivesOf(project: Uuid) -> impl IntoView {
    let live = live::using();
    let of_project = format!("/api/projects/{project}/milestones");
    let read = of_project.clone();
    let objectives = reading(move || {
        live.follow(EntityType::Milestone);
        let at = with_query(&read, &[("limit", Some("100"))]);
        async move {
            let page: PageOf<MilestoneSeen> = api::get(&at).await?;
            let mut all = page.items;
            in_order(&mut all);
            Ok(all)
        }
    });
    let all = Signal::derive(move || objectives.ready().unwrap_or_default());
    let ids = Memo::new(move |_| all.read().iter().map(Known::id).collect::<Vec<_>>());
    let done = how_far("milestone", move || ids.get());
    let (writes, edits) = (RwSignal::new(false), RwSignal::new(None::<MilestoneSeen>));
    let again = Callback::new(move |()| objectives.again());
    let row = move |it: MilestoneSeen| {
        let how_far = of_it(done, it.id);
        view! { <ObjectiveRow it=it among=objectives edits=edits done=ViewFnOnce::from(move || view! { <Done of=how_far /> }) /> }
    };
    view! {
        <Section title=Concept::Objectives.name() count=Signal::derive(move || objectives.ready().map(|all| all.len()))
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("projects.workspace.addObjective") on_press=move || writes.set(true) />
            })>
            <Show when=move || !all.read().is_empty()
                fallback=|| view! { <Nothing says=tr!("projects.workspace.noObjectives") /> }>
                <Rows label=Concept::Objectives.name()><Each of=all row=row /></Rows>
            </Show>
        </Section>
        <Show when=move || writes.get()>
            <WriteObjective to=of_project.clone() open=writes on_done=again />
        </Show>
        {move || edits.get().map(|it| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { edits.set(None) });
            view! { <WriteObjective to=String::new() objective=it open=open on_done=again /> }
        })}
    }
}

#[component]
fn ObjectiveRow(
    it: MilestoneSeen,
    among: Reading<Vec<MilestoneSeen>>,
    edits: RwSignal<Option<MilestoneSeen>>,
    #[prop(into)] done: ViewFnOnce,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let id = it.id;
    let choose = Callback::new(move |status: MilestoneStatus| {
        among.amend(|all| {
            if let Some(it) = all.iter_mut().find(|it| it.id == id) {
                it.status = status.clone();
            }
        });
        let changed = UpdateMilestoneRequest {
            status: Some(status),
            ..Default::default()
        };
        leptos::task::spawn_local(async move {
            match api::change(Method::PATCH, &at(id), Some(&changed)).await {
                Ok(()) => notices.done(tr!("tasks.toast.statusUpdated")),
                Err(why) => notices.failed(why.said()),
            }
            among.again();
        });
    });
    let remove = move || {
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &at(id), None::<&()>).await {
                Ok(()) => {
                    among.again();
                    notices.done(tr!("front.objectives.deleted"));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let edited = it.clone();
    let actions = vec![
        Action::new(tr!("tasks.actions.edit"), lu::LuPencil, move || {
            edits.set(Some(edited.clone()))
        }),
        Action::new(tr!("tasks.actions.delete"), lu::LuTrash2, remove).once_sure(
            tr!("front.objectives.deleteTitle"),
            tr!("front.objectives.deleteBody"),
        ),
    ];
    let (menu_of, over, due) = (it.title.clone(), it.status.is_over(), it.target_date);
    let says = it.description.as_deref().map(words::gist);
    view! {
        <Row title=it.title href=here.leads_to("milestone", &id.to_string()) says=says.unwrap_or_default()
            over=Signal::stored(over)
            facts=ViewFnOnce::from(move || view! {
                <StatusChoice status=Signal::stored(it.status) on_choice=choose />
                {done.run()}
                {due.map(|due| view! { <Due at=due over=over /> })}
            })
            menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
    }
}

/// One to write, or to write again.
#[component]
fn WriteObjective(
    /// The address of those that a new one joins.
    #[prop(into)]
    to: String,
    #[prop(optional)] objective: Option<MilestoneSeen>,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let was = objective.as_ref().map(|it| it.id);
    let due = objective.as_ref().and_then(|it| it.target_date);
    let due = RwSignal::new(due.as_ref().map(day_of).unwrap_or_default());
    let (title, description) = match objective {
        Some(it) => (it.title, it.description.unwrap_or_default()),
        None => Default::default(),
    };
    let (title, description) = (RwSignal::new(title), RwSignal::new(description));
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(title) = filled(title) else {
            return wrong.set(Some(tr!("forms.error.title")));
        };
        let due = due.read_untracked();
        let done = move |says: String| {
            move || {
                on_done.try_run(());
                notices.done(says);
            }
        };
        match was {
            Some(id) => {
                let changed = UpdateMilestoneRequest {
                    title: Some(title),
                    description: Some(description.read_untracked().trim().to_string()),
                    target_date: the_day_said(&due),
                    ..Default::default()
                };
                let done = done(tr!("front.objectives.updated"));
                sends(changed, Method::PATCH, at(id), open, busy, wrong, done);
            }
            None => {
                let new = CreateMilestoneRequest {
                    title,
                    description: filled(description),
                    target_date: a_day(&due),
                };
                let done = done(tr!("projects.workspace.objectiveAdded"));
                sends(new, Method::POST, to.clone(), open, busy, wrong, done);
            }
        }
    };
    let (called, saves) = match was {
        Some(_) => (tr!("front.objectives.edit"), tr!("siteKnowledge.note.save")),
        None => (tr!("projects.workspace.addObjective"), tr!("ui.create")),
    };
    view! {
        <Form title=called save=saves open=open busy=busy on_save=save>
            <Field label=tr!("forms.field.title") value=title error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.optionalDescription") value=description />
            <Field label=tr!("forms.field.targetDate") kind="date" value=due />
        </Form>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_goes_on_comes_first_by_its_date_and_what_is_over_last() {
        let one = |title: &str, status: &str, when: Option<&str>| -> MilestoneSeen {
            let when = when.map(|day| format!("{day}T00:00:00Z"));
            let over = matches!(status, "completed" | "closed");
            let it = serde_json::json!({
                "id": Uuid::nil(), "title": title, "description": null, "status": status,
                "closed_at": when.clone().filter(|_| over), "target_date": when.filter(|_| !over),
                "created_at": "2026-01-01T00:00:00Z", "project_id": Uuid::nil(),
            });
            serde_json::from_value(it).unwrap()
        };
        let mut all = [
            one("ended, nobody knows when", "closed", None),
            one("done long ago", "completed", Some("2025-01-02")),
            one("done", "completed", Some("2026-01-02")),
            one("some day", "open", None),
            one("later", "open", Some("2027-02-01")),
            one("soon", "in_progress", Some("2027-01-01")),
        ];
        in_order(&mut all);
        let order = all.each_ref().map(|it| &*it.title);
        let (ago, unknown) = ("done long ago", "ended, nobody knows when");
        assert_eq!(order, ["soon", "later", "some day", "done", ago, unknown]);
    }
}
