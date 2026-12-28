//! What the conversation asks of whoever is here, and that no message answers: a secret that an agent does not have, and
//! the folder that a task wants to write in. What is said here goes to the server, and never into the conversation.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::ev;
use leptos::prelude::*;
use po_contract::tasks::TaskWhole;
use po_contract::vault::{PlaceAsked, PlaceConfirmed, Reader, SecretAnswer, SecretAsked};
use uuid::Uuid;

use super::beside::{now_ms, ticks};
use super::heard::Heard;
use super::piece::lasts;
use crate::api::{self, Failure};
use crate::live;
use crate::nav::Concept;
use crate::reading::reading;
use crate::safe::{self, Passphrase, Safe, choices, is_wrong_passphrase};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Choice, Select, icon, things};

/// How long what is given can be read, in minutes.
const GIVEN_FOR: [i64; 4] = [60, 1_440, 10_080, 43_200];

/// The secrets that an agent of this conversation asks for. The server holds the list: one that is answered somewhere else
/// goes from here too.
#[component]
pub fn Secrets(id: Uuid, heard: Heard) -> impl IntoView {
    let safe = Safe::using();
    Effect::new(move |_| {
        heard.secrets.track();
        safe.looks();
    });
    let asked = Memo::new(move |_| {
        let mut all = safe.seen.ready().map(|it| it.requests).unwrap_or_default();
        let mine = id.to_string();
        all.retain(|it| it.session_id == mine);
        all
    });
    // One went to the page of the safe, to make one or to put something in it, and comes back.
    let back = window_event_listener(ev::focus, move |_| {
        if asked.try_with_untracked(|it| !it.is_empty()) == Some(true) {
            safe.looks();
        }
    });
    on_cleanup(move || back.remove());
    let says = move || {
        let asked = asked.read();
        let it = asked.last()?;
        Some(format!("{} {}", tr!("siteChat.secretTray.askFor"), it.name))
    };
    view! {
        <p class="po-unseen" role="status">{says}</p>
        <For each=move || asked.get() key=|it| (it.id, it.exists) let(it)><Secret it=it /></For>
    }
}

#[component]
fn Secret(it: SecretAsked) -> impl IntoView {
    let safe = Safe::using();
    let (value, shows) = (RwSignal::new(String::new()), RwSignal::new(false));
    let passphrase = RwSignal::new(String::new());
    let (reader, minutes) = (
        RwSignal::new("session".to_string()),
        RwSignal::new(GIVEN_FOR[0].to_string()),
    );
    // It is there: letting the agent read it is enough, unless one gives it another value.
    let gives = RwSignal::new(!it.exists);
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let is_wrong = RwSignal::new(false);
    let who = Memo::new(move |_| safe.asks_who());
    let locked = Memo::new(move |_| safe.is_locked());
    let request = StoredValue::new(it.clone());
    let sends = move |action: &'static str| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        wrong.set(None);
        is_wrong.set(false);
        leptos::task::spawn_local(async move {
            let it = request.get_value();
            let is_no = action == "decline";
            let (value, passphrase) = (value.get_untracked(), passphrase.get_untracked());
            let project = it.project_slug.as_deref();
            let project = project.filter(|_| *reader.read_untracked() == "project");
            let with = SecretAnswer {
                action,
                value: (action == "provide").then_some(value.as_str()),
                scope: (!is_no).then_some(match project {
                    Some(slug) => Reader::Project(slug),
                    None => Reader::Session(&it.session_id),
                }),
                minutes: minutes.read_untracked().parse().ok().filter(|_| !is_no),
                passphrase: (!is_no && who.get_untracked()).then_some(passphrase.as_str()),
                unlock_minutes: None,
            };
            let answer = safe.answers(it.id, with).await;
            // It is answered: the card is gone, and what was typed in it with it.
            if busy.try_set(false).is_some() {
                return;
            }
            if let Err(why) = answer {
                is_wrong.set(is_wrong_passphrase(&why));
                wrong.set(Some(match is_wrong_passphrase(&why) {
                    true => tr!("session.vaultUnlock.wrongPassphrase"),
                    false => why.said(),
                }));
            }
        });
    };
    let can = move || {
        let knows = !who.get() || !passphrase.read().is_empty();
        !busy.get() && knows && (!gives.get() || !value.read().is_empty())
    };
    let submits = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        if untrack(can) {
            sends(match gives.get_untracked() {
                true => "provide",
                false => "grant",
            });
        }
    };
    let name = it.name.clone();
    let field = move || {
        let label = tr!("siteChat.secretTray.valueAria", name = name);
        let drawing = move || match shows.get() {
            true => (tr!("siteChat.secretTray.hideValue"), lu::LuEyeOff),
            false => (tr!("siteChat.secretTray.showValue"), lu::LuEye),
        };
        view! {
            <div class="po-secret-value">
                <input class="vw-champ-saisie" type=move || if shows.get() { "text" } else { "password" } autocomplete="off" spellcheck="false"
                    autocapitalize="off" dir="ltr" placeholder=tr!("siteChat.secretTray.valuePlaceholder") aria-label=label
                    prop:value=value on:input=move |event| value.set(event_target_value(&event)) />
                <button type="button" class="po-icon-button" aria-label=move || drawing().0 title=move || drawing().0
                    on:click=move |_| shows.update(|it| *it = !*it)>{move || icon(drawing().1)}</button>
            </div>
        }
    };
    let readers = {
        let conversation = Choice::new("session", tr!("siteChat.secretTray.scopeConversation"));
        let project = it.project_slug.as_ref();
        let project = project.map(|slug| {
            Choice::new(
                "project",
                tr!("siteChat.secretTray.scopeProject", slug = slug),
            )
        });
        Signal::stored(
            [Some(conversation), project]
                .into_iter()
                .flatten()
                .collect(),
        )
    };
    let field = StoredValue::new(field);
    let form = move || {
        let field = field.get_value();
        view! {
            <Show when=move || who.get()>
                <Passphrase says=Some(Signal::derive(move || match locked.get() {
                    true => tr!("siteChat.secretTray.vaultLocked"),
                    false => tr!("siteChat.secretTray.confirmWith"),
                })) value=passphrase is_wrong=is_wrong />
            </Show>
            {move || match gives.get() {
                true => field.clone()().into_any(),
                false => view! {
                    <p class="po-secret-there">{tr!("siteChat.secretTray.alreadyInVault")}" "
                        <button type="button" class="po-link" on:click=move |_| gives.set(true)>{tr!("siteChat.secretTray.replaceValue")}</button></p>
                }
                .into_any(),
            }}
            <div class="po-secret-given">
                <span>{tr!("siteChat.secretTray.accessFor")}</span>
                <Select label=tr!("siteChat.secretTray.accessScope") choices=readers value=reader />
                <Select label=tr!("siteChat.secretTray.accessDuration") choices=choices(&GIVEN_FOR, |it| it) value=minutes />
                <button type="submit" class="vw-bouton vw-bouton--primaire" disabled=move || !can()>
                    {move || match gives.get() {
                        true => tr!("siteChat.secretTray.provide"),
                        false => tr!("siteChat.secretTray.allow"),
                    }}
                </button>
            </div>
        }
    };
    // Nothing can be given where there is no safe, or where it cannot be read.
    let cannot = Memo::new(move |_| {
        let seen = safe.seen.ready()?;
        match seen.unavailable {
            Some(why) => Some(Some(why)),
            None => (!seen.initialized).then_some(None),
        }
    });
    let body = move || {
        match cannot.get() {
        Some(Some(why)) => view! { <p class="vw-champ-erreur">{why}</p> }.into_any(),
        Some(None) => view! {
            <p>{tr!("siteChat.secretTray.noVault")}" "
                <a class="po-link" href=safe::PAGE rel="external" target="_blank">{tr!("siteChat.secretTray.createVault")}</a>
                " "{tr!("siteChat.secretTray.comeBack")}</p>
        }
        .into_any(),
        None => form().into_any(),
    }
    };
    view! {
        <form class="po-demand" on:submit=submits aria-busy=move || busy.get().to_string()>
            <p class="po-demand-head">{icon(lu::LuKeyRound)}<span>{tr!("siteChat.secretTray.askFor")}" "<code dir="ltr">{it.name}</code></span>
                <button type="button" class="po-icon-button" disabled=busy aria-label=tr!("siteChat.secretTray.declineAria")
                    title=tr!("siteChat.secretTray.decline") on:click=move |_| sends("decline")>{icon(lu::LuX)}</button>
            </p>
            {(!it.reason.trim().is_empty()).then(|| view! { <p class="po-demand-why" dir="auto">{tr!("siteChat.secretTray.reason", reason = it.reason)}</p> })}
            {body}
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </form>
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stands {
    Open,
    Confirmed,
    Rejected,
    /// Nobody answered in time: it is asked again when the task is given again.
    Expired,
}

/// One that is on the screen, and stays there until somebody read what became of it.
#[derive(Clone)]
struct Place {
    it: PlaceAsked,
    stands: RwSignal<Stands>,
}

/// What the server says that waits, next to what is on the screen. One that it no longer has was answered somewhere else,
/// or was left for too long.
fn follows(known: &mut Vec<Place>, waits: Vec<PlaceAsked>, now: i64) {
    known.retain(|one| {
        let is_open = one.stands.get_untracked() == Stands::Open;
        let waits = waits
            .iter()
            .any(|it| it.placement_id == one.it.placement_id);
        if is_open && !waits && is_late(&one.it, now) {
            one.stands.set(Stands::Expired);
            return true;
        }
        !is_open || waits
    });
    for it in waits {
        if known
            .iter()
            .all(|one| one.it.placement_id != it.placement_id)
        {
            let stands = RwSignal::new(Stands::Open);
            known.push(Place { it, stands });
        }
    }
}

fn is_late(it: &PlaceAsked, now: i64) -> bool {
    it.expires_at
        .is_some_and(|until| until.timestamp_millis() <= now)
}

/// The folders that a task of this person waits to write in. A conversation that nobody holds, that of an agent or the
/// copy of another one, answers nothing.
#[component]
pub fn Places(is_held: Memo<bool>) -> impl IntoView {
    let live = live::using();
    let waits = reading(move || {
        live.follow_places();
        let is_held = is_held.get();
        async move {
            match is_held {
                true => api::get::<Vec<PlaceAsked>>("/api/execution-places?status=pending").await,
                false => std::future::pending().await,
            }
        }
    });
    let known = RwSignal::new(Vec::<Place>::new());
    Effect::new(move |_| {
        if let Some(waits) = waits.ready() {
            known.update(|known| follows(known, waits, now_ms()));
        }
    });
    let leaves = move |id: Uuid| known.update(|all| all.retain(|it| it.it.placement_id != id));
    view! {
        <Show when=move || is_held.get()>
            <For each=move || known.get() key=|it| it.it.placement_id let(place)>
                <Where place=place leaves=Callback::new(leaves) />
            </For>
        </Show>
    }
}

/// The one that wants to write there, by its title once it is read.
#[component]
fn Task(id: Uuid) -> impl IntoView {
    let to = Here::using().one(Concept::Tasks, id);
    let task =
        reading(move || async move { api::get::<TaskWhole>(&format!("/api/tasks/{id}")).await });
    let title = Memo::new(move |_| task.ready()?.task.title);
    move || {
        let title = title.get()?;
        Some(
            view! { <p class="po-demand-task"><a href=move || to.get()>{icon(things::drawing_of("task"))}<bdi>{title}</bdi></a></p> },
        )
    }
}

#[component]
fn Where(place: Place, leaves: Callback<Uuid>) -> impl IntoView {
    let Place { it, stands } = place;
    let id = it.placement_id;
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let is_open = Memo::new(move |_| stands.get() == Stands::Open);
    let now = RwSignal::new(now_ms());
    ticks(now, is_open.into());
    let until = it.expires_at.map(|it| it.timestamp_millis());
    Effect::new(move |_| {
        if is_open.get() && until.is_some_and(|it| it <= now.get()) {
            stands.set(Stands::Expired);
        }
    });
    let path = StoredValue::new(it.path.clone());
    let answers = move |yes: bool| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            let at = format!("/api/execution-places/{id}");
            let path = path.get_value();
            let answer = match yes {
                true => {
                    // Word for word: the server compares it with what it asked.
                    let with = PlaceConfirmed { path: &path };
                    api::change(Method::POST, &format!("{at}/confirm"), Some(&with)).await
                }
                false => api::change(Method::POST, &format!("{at}/reject"), None::<&()>).await,
            };
            if busy.try_set(false).is_some() {
                return;
            }
            let detail = |says: String, why: &Failure| format!("{says} ({})", why.said());
            match answer {
                Ok(()) if yes => stands.set(Stands::Confirmed),
                Ok(()) => stands.set(Stands::Rejected),
                Err(Failure::Refused { status: 410, .. }) => stands.set(Stands::Expired),
                Err(why) => {
                    let says = match &why {
                        Failure::Refused { status: 403, .. } => tr!("execConfirm.error.forbidden"),
                        Failure::Refused { status: 409, .. } => tr!("execConfirm.error.conflict"),
                        _ => tr!("execConfirm.error.other"),
                    };
                    wrong.set(Some(detail(says, &why)));
                }
            }
        });
    };
    let left = move || {
        let left = until? - now.get();
        (left > 0).then(|| tr!("front.chat.expiresIn", time = lasts(left)))
    };
    let became = move || match stands.get() {
        Stands::Open => String::new(),
        Stands::Confirmed => tr!("execConfirm.state.confirmed"),
        Stands::Rejected => tr!("execConfirm.state.rejected"),
        Stands::Expired => tr!("execConfirm.state.expired"),
    };
    let task = it.task_id.map(|id| view! { <Task id=id /> });
    view! {
        <section class="po-demand" class=("po-demand--over", move || !is_open.get()) role="group" aria-label=tr!("execConfirm.aria")>
            <p class="po-demand-head">{icon(lu::LuFolderGit2)}<span>{tr!("execConfirm.title")}</span>
                <Show when=move || !is_open.get()>
                    <button type="button" class="po-icon-button" aria-label=tr!("ui.close") title=tr!("ui.close") on:click=move |_| leaves.run(id)>{icon(lu::LuX)}</button>
                </Show>
            </p>
            <p class="po-demand-path"><code dir="ltr">{it.path}</code></p>
            {task}
            <Show when=move || is_open.get() fallback=move || view! { <p role="status">{became}</p> }>
                <p class="po-demand-why">{tr!("execConfirm.hint")}" "{left}</p>
                <div class="po-asks-answers">
                    <button type="button" class="vw-bouton vw-bouton--primaire" disabled=busy on:click=move |_| answers(true)>{tr!("execConfirm.allow")}</button>
                    <button type="button" class="vw-bouton vw-bouton--fantome" disabled=busy on:click=move |_| answers(false)>{tr!("execConfirm.reject")}</button>
                </div>
            </Show>
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::DateTime;

    fn asked(id: u128, until: i64) -> PlaceAsked {
        PlaceAsked {
            placement_id: Uuid::from_u128(id),
            path: format!("/w/{id}"),
            branch: String::new(),
            task_id: None,
            expires_at: DateTime::from_timestamp_millis(until),
        }
    }

    #[test]
    fn a_place_goes_when_it_is_answered_elsewhere_and_says_when_nobody_answered() {
        let owner = Owner::new();
        owner.set();
        let mut known = Vec::new();
        follows(
            &mut known,
            vec![asked(1, 100), asked(2, 100), asked(3, 100)],
            0,
        );
        assert_eq!(known.len(), 3);
        // Answered here: what became of it stays until one leaves it.
        known[0].stands.set(Stands::Confirmed);
        follows(&mut known, vec![asked(2, 100), asked(4, 200)], 50);
        let ids: Vec<u128> = known
            .iter()
            .map(|it| it.it.placement_id.as_u128())
            .collect();
        assert_eq!(ids, [1, 2, 4]);
        // The time of one is over, and not that of the other, which somebody answered.
        follows(&mut known, vec![], 150);
        let stands: Vec<_> = known.iter().map(|it| it.stands.get_untracked()).collect();
        assert_eq!(stands, [Stands::Confirmed, Stands::Expired]);
        assert_eq!(known[1].it.placement_id.as_u128(), 2);
    }
}
