//! What the pages of a task, of a plan and of a project have in common.

use chrono::{DateTime, Datelike, NaiveDate, NaiveTime, Utc};
use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::dates::DateChange;
use po_contract::tasks::{CommitSeen, LinkCommitRequest};
use serde::Serialize;

use super::relations::{Linked, unlink};
use crate::api::{self, encoded};
use crate::moment::{self, Moment};
use crate::reading::Reading;
use crate::tr;
use crate::ui::{
    Action, Fact, Field, Form, Notices, RelativeTime, Row, RowMenu, Tone, copied, icon,
    use_notices, words,
};

/// At the end of the title of a part: what one adds to it.
#[component]
pub fn AddButton(
    #[prop(into)] says: String,
    on_press: impl Fn() + Send + Sync + 'static,
) -> impl IntoView {
    view! {
        <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit" on:click=move |_| on_press()>
            {icon(lu::LuPlus)}{says}
        </button>
    }
}

/// A line where there is nothing.
#[component]
pub fn Nothing(#[prop(into)] says: String) -> impl IntoView {
    view! { <p class="po-low">{says}</p> }
}

/// Sends a form: what was wrong is said in it, and it closes once it is done.
pub fn sends(
    with: impl Serialize + 'static,
    method: Method,
    at: String,
    open: RwSignal<bool>,
    busy: RwSignal<bool>,
    wrong: RwSignal<Option<String>>,
    done: impl FnOnce() + 'static,
) {
    busy.set(true);
    leptos::task::spawn_local(async move {
        match api::change(method, &at, Some(&with)).await {
            Ok(()) => {
                done();
                open.try_set(false);
            }
            Err(why) => {
                wrong.try_set(Some(why.said()));
                busy.try_set(false);
            }
        }
    });
}

/// Takes away what is at this address, and says how it went.
pub fn takes_away(notices: Notices, at: String, done: String, again: Callback<()>) {
    takes_away_with(notices, at, None, done, again);
}

/// The same, with what the address cannot say.
pub fn takes_away_with(
    notices: Notices,
    at: String,
    with: Option<serde_json::Value>,
    done: String,
    again: Callback<()>,
) {
    leptos::task::spawn_local(async move {
        match api::change(Method::DELETE, &at, with.as_ref()).await {
            Ok(()) => notices.done(done),
            Err(why) => notices.failed(why.said()),
        }
        // When it could not be, it may be that somebody took it away before.
        again.try_run(());
    });
}

/// What was typed in a field, when something was.
pub fn filled(value: RwSignal<String>) -> Option<String> {
    let value = value.read_untracked().trim().to_string();
    Some(value).filter(|it| !it.is_empty())
}

/// The commits that a plan or a task led to.
#[component]
pub fn Commits(
    /// The address of what they are linked to.
    #[prop(into)]
    of: String,
    commits: Reading<Vec<CommitSeen>>,
    #[prop(into)] nothing: String,
    on_link: Callback<()>,
) -> impl IntoView {
    let (notices, of) = (use_notices(), StoredValue::new(of));
    let again = Callback::new(move |()| commits.again());
    let row = move |it: CommitSeen| {
        let short: String = it.hash.chars().take(7).collect();
        let title = words::title(&it.message).unwrap_or_else(|| short.clone());
        let one_less = format!("{}/commits/{}", of.read_value(), encoded(&it.hash));
        let done = tr!("front.links.commitUnlinked", sha = short);
        let (hash, menu_of) = (it.hash, title.clone());
        let copy = {
            let short = short.clone();
            move || copied(notices, hash.clone(), tr!("commits.copied", sha = short))
        };
        let copy = Action::new(tr!("commits.copy", sha = short), lu::LuCopy, copy);
        let actions = vec![copy, unlink(one_less, done, again)];
        let when = it.timestamp.timestamp_millis();
        view! {
            <Row title=title leading=ViewFnOnce::from(|| icon(lu::LuGitCommitHorizontal))
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=when /> })
                facts=ViewFnOnce::from(move || view! { <code>{short}</code><Fact says=it.author /> })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
        }
    };
    view! {
        <Linked title=tr!("taskDetail.commits.title") of=commits.state again=again nothing=nothing row=row
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("taskDetail.commits.link") on_press=move || on_link.run(()) />
            }) />
    }
}

#[component]
pub fn LinkCommit(
    /// The address of what it is linked to.
    #[prop(into)]
    to: String,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let notices = use_notices();
    let hash = RwSignal::new(String::new());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let save = move || {
        let Some(commit_hash) = filled(hash) else {
            return wrong.set(Some(tr!("forms.error.required")));
        };
        let at = format!("{to}/commits");
        let with = LinkCommitRequest { commit_hash };
        sends(with, Method::POST, at, open, busy, wrong, move || {
            on_done.try_run(());
            notices.done(tr!("taskDetail.toast.commitLinked"));
        });
    };
    view! {
        <Form title=tr!("taskDetail.dialog.linkCommit") save=tr!("taskDetail.dialog.link") open=open busy=busy on_save=save>
            <Field label=tr!("tasks.rows.commitSha") value=hash error=wrong autofocus=true />
            <p class="po-hint">{tr!("front.tasks.wholeHash")}</p>
        </Form>
    }
}

/// The day of a date that somebody gave, as a field of days has it. It is the same day wherever one looks from.
pub fn day_of(at: &DateTime<Utc>) -> String {
    at.date_naive().to_string()
}

/// What a field of days gives: when that day begins. None when it is empty.
pub fn a_day(typed: &str) -> Option<DateTime<Utc>> {
    let day = typed.parse::<NaiveDate>().ok()?;
    Some(day.and_time(NaiveTime::MIN).and_utc())
}

/// What a field of days does to the date that is kept: another one, or none any more when it is emptied.
pub fn the_day_said(typed: &str) -> DateChange {
    a_day(typed).map_or(DateChange::Taken, DateChange::To)
}

/// When it is due, and that this day is over when it is.
#[component]
pub fn Due(at: DateTime<Utc>, over: bool) -> impl IntoView {
    let day = moment::the_day(at.year(), at.month(), at.day());
    let ended = (at.timestamp_millis() + A_DAY_MS) as f64;
    let late = !over && ended < Moment::now().ms;
    let (says, class) = match late {
        true => (tr!("milestones.overdue", date = day), Tone::Warning.class()),
        false => (tr!("milestones.due", date = day), ""),
    };
    view! { <span class=format!("po-fact {class}")>{icon(lu::LuCalendar)}<bdi>{says}</bdi></span> }
}

const A_DAY_MS: i64 = 86_400_000;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_day_is_given_back_as_it_was_typed() {
        let day = a_day("2027-01-31").unwrap();
        assert_eq!(day.to_rfc3339(), "2027-01-31T00:00:00+00:00");
        assert_eq!(day_of(&day), "2027-01-31");
        assert_eq!(a_day(""), None);
        assert_eq!(the_day_said("2027-01-31"), DateChange::To(day));
        assert_eq!(the_day_said(""), DateChange::Taken);
    }
}
