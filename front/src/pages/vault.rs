//! The safe: what is in it, by name; who may read each, and until when; and what agents ask for. No value ever comes out
//! of it on a screen.

mod access;
mod write;

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::engines::Engines;
use po_contract::vault::{Grant, Reader, SecretKept, VaultSeen, Which};

use self::access::Give;
use self::write::Write;
use super::parts::{AddButton, takes_away};
use super::providers;
use crate::api;
use crate::chat::Secret;
use crate::moment::{Moment, in_full, now_ms};
use crate::reading::{Answer, Reading, reading};
use crate::safe::{Entry, Opening, Proven, Safe, Typed};
use crate::tr;
use crate::ui::{
    Action, Explained, Fact, Page, RelativeTime, Row, RowMenu, Rows, RowsToCome, Section, Tone,
    TryAgain, icon, use_notices,
};

/// The engines, by the names that somebody gave them. Until they are read, their identifiers say who they are.
type Known = Reading<Engines>;

fn when(at: chrono::DateTime<chrono::Utc>) -> String {
    in_full(&Moment::at(at.timestamp_millis()))
}

/// Who may read, in words.
fn who(it: &Reader, engines: Known) -> String {
    match it {
        Reader::Anywhere => tr!("vault.grants.scopeAnywhere"),
        Reader::Project(slug) => tr!("vault.grants.describeProject", value = slug),
        Reader::Session(id) => {
            let short: String = id.chars().take(8).collect();
            tr!("vault.grants.describeSession", id = short)
        }
        Reader::Provider(id) => match id.split_once(':') {
            Some(("tool", name)) => tr!("front.vault.searchEngine", name = name),
            Some(("trigger", _)) => tr!("front.vault.ingress"),
            _ => {
                let known = engines.ready().map(|it| it.providers).unwrap_or_default();
                let known = known.into_iter().find(|it| it.id == *id);
                known.map_or_else(|| id.clone(), |it| it.label)
            }
        },
    }
}

/// Its page, when it is an engine.
fn leads_to(it: &Reader) -> Option<String> {
    match it {
        Reader::Provider(id) if !id.contains(':') => Some(providers::page_of(id)),
        _ => None,
    }
}

/// The next time that something of it ends by itself: it is read again then.
fn next_end(seen: &VaultSeen, now: i64) -> Option<i64> {
    let grants = seen.grants.iter().map(|it| it.expires_at);
    let ends = grants.chain(seen.unlocked_until);
    let ends = ends.map(|it| it.timestamp_millis());
    ends.filter(|it| *it > now).min()
}

/// Reads it again when something of it ends.
fn follows(safe: Safe) {
    /// The longest that a browser waits: it is asked again after.
    const AT_MOST: i64 = 1 << 30;
    let timer = StoredValue::new_local(None::<TimeoutHandle>);
    let clears = move || {
        if let Some(it) = timer.try_update_value(Option::take).flatten() {
            it.clear();
        }
    };
    Effect::new(move |_| {
        clears();
        let Some(seen) = safe.seen.ready() else {
            return;
        };
        let now = now_ms();
        let Some(end) = next_end(&seen, now) else {
            return;
        };
        // A little after: the clock of the server is not this one.
        let wait = (end - now + 700).min(AT_MOST).unsigned_abs();
        let wait = std::time::Duration::from_millis(wait);
        timer.set_value(set_timeout_with_handle(move || safe.looks(), wait).ok());
    });
    on_cleanup(clears);
}

/// What one is about to do.
#[derive(Clone, PartialEq)]
enum Doing {
    Add,
    /// Another value for this one.
    Replace(SecretKept),
    Drop(String),
    /// To let somebody read this one, or one that is not chosen yet.
    Give(Option<String>),
}

#[component]
pub fn Vault() -> impl IntoView {
    let safe = Safe::using();
    safe.looks();
    follows(safe);
    let engines: Known = reading(|| api::get("/api/chat/providers"));
    let doing = RwSignal::new(None::<Doing>);
    let again = Callback::new(move |()| safe.looks());
    let is_there = Memo::new(move |_| {
        let seen = safe.seen.ready();
        seen.map(|it| it.initialized && it.unavailable.is_none())
    });
    let is_open = Memo::new(move |_| {
        let until = safe.seen.ready()?.unlocked_until?;
        (!safe.is_locked()).then_some(until)
    });
    let failed = Memo::new(move |_| match safe.seen.get() {
        Answer::Failed(why) => Some(why),
        _ => None,
    });
    let body = move || {
        if let Some(why) = failed.get() {
            return view! { <TryAgain title=tr!("front.vault.failed") why=why again=again /> }
                .into_any();
        }
        match is_there.get() {
            None => view! { <RowsToCome rows=3 /> }.into_any(),
            Some(false) => view! { <Make /> }.into_any(),
            Some(true) => view! {
                <Door until=is_open />
                <Asked />
                <Secrets engines=engines doing=doing />
                <Access engines=engines doing=doing />
            }
            .into_any(),
        }
    };
    let form = move || {
        let which = doing.get()?;
        let open = RwSignal::new(true);
        Effect::new(move |_| {
            if !open.get() {
                doing.set(None);
            }
        });
        Some(match which {
            Doing::Add => view! { <Write was=None open=open /> }.into_any(),
            Doing::Replace(it) => view! { <Write was=Some(it) open=open /> }.into_any(),
            Doing::Give(name) => view! { <Give name=name engines=engines open=open /> }.into_any(),
            Doing::Drop(name) => view! { <Drops name=name open=open /> }.into_any(),
        })
    };
    view! {
        <main class="po-alone">
            <Page title=tr!("vault.title") says=tr!("vault.description")
                action=ViewFnOnce::from(|| view! { <a class="vw-bouton" href="/next/">{tr!("nav.workspaces")}</a> })
                under=ViewFnOnce::from(|| view! {
                    <Explained key="vault" what=tr!("vault.explain.what") why=tr!("vault.explain.why") different=tr!("vault.explain.different") />
                })>
                {body}
            </Page>
        </main>
        {form}
    }
}

/// There is none, or nobody can read it.
#[component]
fn Make() -> impl IntoView {
    let (safe, typed) = (Safe::using(), Typed::here());
    let busy = RwSignal::new(false);
    let can = Memo::new(move |_| safe.is_broken().is_none());
    let submits = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        leptos::task::spawn_local(async move {
            safe.takes(typed).await;
            busy.try_set(false);
        });
    };
    view! {
        <form class="po-make" on:submit=submits>
            <Entry typed=typed />
            <Show when=move || can.get()>
                <button type="submit" class="vw-bouton vw-bouton--primaire" disabled=busy>{tr!("vault.create.submit")}</button>
            </Show>
        </form>
    }
}

/// Whether it is open, and until when.
#[component]
fn Door(until: Memo<Option<chrono::DateTime<chrono::Utc>>>) -> impl IntoView {
    let (safe, notices) = (Safe::using(), use_notices());
    let closes = move |_| {
        leptos::task::spawn_local(async move {
            if let Err(why) = safe.closes().await {
                notices.failed(why.said());
            }
        });
    };
    move || {
        match until.get() {
        Some(until) => view! {
            <div class="po-door">
                <p class=format!("po-status {}", Tone::Success.class())>{icon(lu::LuLockOpen)}
                    <span>{tr!("vault.lock.openUntil")}" "<b>{when(until)}</b>" "{tr!("vault.lock.openUntilTail")}</span></p>
                <button type="button" class="vw-bouton vw-bouton--petit" on:click=closes>{icon(lu::LuLock)}{tr!("vault.lock.lockNow")}</button>
            </div>
        }
        .into_any(),
        None => view! {
            <div class="po-door"><Opening on_open=Callback::new(|()| {}) done=tr!("session.vaultUnlock.done") /></div>
        }
        .into_any(),
    }
    }
}

/// What agents wait for, in any conversation: the same card as there.
#[component]
fn Asked() -> impl IntoView {
    let safe = Safe::using();
    let all = Memo::new(move |_| safe.seen.ready().map(|it| it.requests).unwrap_or_default());
    let count = Signal::derive(move || Some(all.read().len()));
    view! {
        <Show when=move || !all.read().is_empty()>
            <Section title=tr!("vault.requests.title") says=tr!("vault.requests.description") count=count>
                <For each=move || all.get() key=|it| (it.id, it.exists) let(it)><Secret it=it /></For>
            </Section>
        </Show>
    }
}

#[component]
fn Secrets(engines: Known, doing: RwSignal<Option<Doing>>) -> impl IntoView {
    let safe = Safe::using();
    let all = Memo::new(move |_| safe.seen.ready().map(|it| it.secrets).unwrap_or_default());
    let grants = Memo::new(move |_| safe.seen.ready().map(|it| it.grants).unwrap_or_default());
    let row = move |it: SecretKept| {
        let name = StoredValue::new(it.name.clone());
        let kept = StoredValue::new(it.clone());
        let does =
            move |what: fn(SecretKept) -> Doing| move || doing.set(Some(what(kept.get_value())));
        let actions = vec![
            Action::new(
                tr!("front.vault.letRead"),
                lu::LuUserCheck,
                does(|it| Doing::Give(Some(it.name))),
            ),
            Action::new(
                tr!("front.vault.replace"),
                lu::LuPencil,
                does(Doing::Replace),
            ),
            Action::new(
                tr!("providerAdmin.ui.delete"),
                lu::LuTrash2,
                does(|it| Doing::Drop(it.name)),
            ),
        ];
        let readers = move || {
            let grants = grants.get();
            let mut readers: Vec<Reader> = Vec::new();
            for it in grants {
                let is_new = !readers.contains(&it.scope);
                if is_new && name.with_value(|name| it.secrets.has(name)) {
                    readers.push(it.scope);
                }
            }
            match readers.is_empty() {
                true => view! { <Fact drawing=lu::LuEyeOff says=tr!("front.vault.nobodyReads") /> }
                    .into_any(),
                false => readers
                    .into_iter()
                    .map(|it| view! { <Fact drawing=lu::LuUserCheck says=who(&it, engines) /> })
                    .collect_view()
                    .into_any(),
            }
        };
        let menu_of = it.name.clone();
        let since = it.updated_at.timestamp_millis();
        let title = tr!(
            "vault.secrets.createdModified",
            created = when(it.created_at),
            updated = when(it.updated_at)
        );
        view! {
            <Row title=it.name says=it.description.unwrap_or_default() leading=ViewFnOnce::from(|| icon(lu::LuKeyRound))
                trailing=ViewFnOnce::from(move || view! { <span title=title><RelativeTime ms=since /></span> })
                facts=ViewFnOnce::from(move || view! { {readers} })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=actions /> }) />
        }
    };
    let count = Signal::derive(move || Some(all.read().len()));
    view! {
        <Section title=tr!("vault.secrets.title") says=tr!("vault.secrets.descriptionUnlocked") count=count
            action=ViewFnOnce::from(move || view! {
                <AddButton says=tr!("front.vault.add") on_press=move || doing.set(Some(Doing::Add)) />
            })>
            <Show when=move || !all.read().is_empty() fallback=|| view! { <p class="po-low">{tr!("vault.secrets.none")}</p> }>
                <Rows label=tr!("vault.secrets.title")>
                    <For each=move || all.get() key=|it| (it.name.clone(), it.updated_at) let(it)>{row(it)}</For>
                </Rows>
            </Show>
        </Section>
    }
}

/// Who may read what, until when. To take it back needs no passphrase: it only gives less.
#[component]
fn Access(engines: Known, doing: RwSignal<Option<Doing>>) -> impl IntoView {
    let (safe, notices) = (Safe::using(), use_notices());
    let all = Memo::new(move |_| safe.seen.ready().map(|it| it.grants).unwrap_or_default());
    let again = Callback::new(move |()| safe.looks());
    let row = move |it: Grant| {
        let what = match &it.secrets {
            Which::All => tr!("vault.grants.allSecrets"),
            Which::Names(names) => names.join(", "),
        };
        let name = who(&it.scope, engines);
        let is_wide = it.scope == Reader::Anywhere || it.secrets == Which::All;
        let is_server = matches!(it.scope, Reader::Provider(_));
        let drawing = match &it.scope {
            Reader::Provider(_) => lu::LuServer,
            Reader::Project(_) => lu::LuFolder,
            Reader::Session(_) => lu::LuMessageSquare,
            Reader::Anywhere => lu::LuUsers,
        };
        let to = format!("/api/vault/grants/{}", it.id);
        let done = tr!("front.vault.takenBack", who = name.clone());
        let revoke = Action::new(tr!("vault.grants.revoke"), lu::LuShieldOff, move || {
            takes_away(notices, to.clone(), done.clone(), again)
        });
        let title = tr!("front.vault.takeBack", who = name.clone());
        let revoke = revoke.once_sure(title, tr!("front.vault.takeBackSays"));
        let menu_of = name.clone();
        let until = tr!("vault.grants.until", time = when(it.expires_at));
        let href = leads_to(&it.scope);
        view! {
            <Row title=name href=href says=it.note.unwrap_or_default() leading=ViewFnOnce::from(move || icon(drawing))
                facts=ViewFnOnce::from(move || view! {
                    <Fact drawing=lu::LuKeyRound says=what />
                    <Fact drawing=lu::LuTimer says=until />
                    {is_server.then(|| view! { <Fact says=tr!("front.vault.serverOnly") /> })}
                    {is_wide.then(|| view! { <span class=format!("po-status {}", Tone::Warning.class())>{icon(lu::LuTriangleAlert)}{tr!("front.vault.wide")}</span> })}
                })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![revoke] /> }) />
        }
    };
    let count = Signal::derive(move || Some(all.read().len()));
    let can = Memo::new(move |_| safe.seen.ready().is_some_and(|it| !it.secrets.is_empty()));
    view! {
        <Section title=tr!("vault.grants.title") says=tr!("vault.grants.description") count=count
            action=ViewFnOnce::from(move || view! {
                <Show when=move || can.get()>
                    <AddButton says=tr!("front.vault.giveAccess") on_press=move || doing.set(Some(Doing::Give(None))) />
                </Show>
            })>
            <Show when=move || !all.read().is_empty() fallback=|| view! { <p class="po-low">{tr!("vault.grants.none")}</p> }>
                <Rows label=tr!("vault.grants.title")>
                    <For each=move || all.get() key=|it| it.id let(it)>{row(it)}</For>
                </Rows>
            </Show>
        </Section>
    }
}

#[component]
fn Drops(name: String, open: RwSignal<bool>) -> impl IntoView {
    let (safe, notices) = (Safe::using(), use_notices());
    let title = tr!("vault.secrets.deleteAria", name = name.clone());
    let done = tr!("front.vault.dropped", name = name.clone());
    let does = move || {
        let name = name.clone();
        async move { safe.drops(&name).await }
    };
    view! {
        <Proven title=title says=tr!("front.vault.dropSays") save=tr!("providerAdmin.ui.delete") open=open does=does
            on_done=Callback::new(move |()| notices.done(done.clone())) />
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn it_is_read_again_when_the_first_thing_ends() {
        let seen: VaultSeen = serde_json::from_value(json!({
            "initialized": true, "unlocked_until": "1970-01-01T00:00:09Z",
            "grants": [
                {"id": uuid::Uuid::nil(), "secrets": {"kind": "all"}, "scope": {"kind": "anywhere"},
                    "created_at": "1970-01-01T00:00:00Z", "expires_at": "1970-01-01T00:00:05Z"},
                {"id": uuid::Uuid::nil(), "secrets": {"kind": "names", "names": ["a"]},
                    "scope": {"kind": "provider", "value": "tool:brave"},
                    "created_at": "1970-01-01T00:00:00Z", "expires_at": "1970-01-01T00:00:20Z"},
            ],
        }))
        .unwrap();
        assert_eq!(next_end(&seen, 0), Some(5_000));
        assert_eq!(next_end(&seen, 5_000), Some(9_000));
        assert_eq!(next_end(&seen, 30_000), None);
        // A search engine is no engine of the conversations: it has no page.
        assert_eq!(leads_to(&seen.grants[1].scope), None);
        let it = Reader::Provider("deepseek".into());
        assert_eq!(leads_to(&it).as_deref(), Some("/next/providers/deepseek"));
    }
}
