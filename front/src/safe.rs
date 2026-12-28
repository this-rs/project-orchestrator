//! The safe of the secrets, opened where one is: next to the agent that asks for one, or to the engine whose key is there.
//!
//! The passphrase goes to the server, once, and stays nowhere. What the server gives for it says that whoever is at this
//! page knows it: the page keeps it in its memory, and sends it with what gives something to an agent. Another page, or
//! this one read again, has to ask for the passphrase, even while the safe is open.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use po_contract::vault::{SecretAnswer, SecretAnswered, Unlock, Unlocked, VaultSeen};
use uuid::Uuid;

use crate::api::{self, Asked, Failure};
use crate::reading::{Reading, reading};
use crate::tr;
use crate::ui::{Choice, Select, icon, span};

/// The whole of it. These screens do not have all of it yet: it is that of the others.
pub const PAGE: &str = "/vault";

/// How long it stays open, in minutes.
const OPEN_FOR: [i64; 4] = [15, 60, 240, 720];
/// What is proposed: a longer time is chosen each time, and is never what happens by itself.
const USUALLY: i64 = 60;

#[derive(Clone, Copy)]
pub struct Safe {
    pub seen: Reading<VaultSeen>,
    /// Nothing is asked of the server until something depends on it.
    wanted: RwSignal<bool>,
    proof: RwSignal<Option<String>>,
    /// For how long it is opened next.
    minutes: RwSignal<String>,
}

/// For all that is under it.
pub fn provide() {
    let wanted = RwSignal::new(false);
    provide_context(Safe {
        seen: reading(move || {
            let wanted = wanted.get();
            async move {
                match wanted {
                    true => api::get("/api/vault").await,
                    false => std::future::pending().await,
                }
            }
        }),
        wanted,
        proof: RwSignal::new(None),
        minutes: RwSignal::new(USUALLY.to_string()),
    });
}

pub fn choices(minutes: &'static [i64], says: fn(String) -> String) -> Signal<Vec<Choice>> {
    let one = |it: &i64| Choice {
        value: it.to_string(),
        label: says(span(*it)),
    };
    let all: Vec<_> = minutes.iter().map(one).collect();
    Signal::stored(all)
}

/// The passphrase was not the one, whatever the language of the server.
pub fn is_wrong_passphrase(why: &Failure) -> bool {
    matches!(why, Failure::Refused { status: 403, why, .. } if why.to_lowercase().contains("wrong passphrase"))
}

/// What was given for the passphrase is worth nothing any more.
fn is_stale(why: &Failure) -> bool {
    match why {
        Failure::Refused { status: 409, .. } => true,
        Failure::Refused { why, .. } => why.to_lowercase().contains("passphrase"),
        _ => false,
    }
}

impl Safe {
    pub fn using() -> Self {
        expect_context()
    }

    /// Reads it, now that something depends on it.
    pub fn looks(self) {
        match self.wanted.get_untracked() {
            true => self.seen.again(),
            false => self.wanted.set(true),
        }
    }

    /// There is one, that can be opened here, and nobody did.
    pub fn is_locked(self) -> bool {
        let now = js_sys::Date::now() as i64;
        self.seen.ready().is_some_and(|it| {
            let is_open = it
                .unlocked_until
                .is_some_and(|it| it.timestamp_millis() > now);
            it.initialized && it.unavailable.is_none() && !is_open
        })
    }

    /// Whoever is here has to say the passphrase before they give anything.
    pub fn asks_who(self) -> bool {
        self.proof.read().is_none() || self.is_locked()
    }

    fn minutes(self) -> i64 {
        let chosen = self.minutes.get_untracked().parse();
        chosen.unwrap_or(USUALLY)
    }

    fn opened(self, proof: String) {
        self.proof.set(Some(proof));
        if self.minutes() > USUALLY {
            self.minutes.set(USUALLY.to_string());
        }
    }

    async fn opens(self, passphrase: &str) -> Asked<()> {
        let with = Unlock {
            passphrase,
            minutes: self.minutes(),
        };
        let given: Unlocked = api::write(Method::POST, "/api/vault/unlock", &with).await?;
        if !self.proof.is_disposed() {
            self.opened(given.unlock_proof);
            self.looks();
        }
        Ok(())
    }

    /// What one says to an agent that asks for a secret. With a passphrase, the safe is opened at the same time.
    pub async fn answers(self, id: Uuid, mut with: SecretAnswer<'_>) -> Asked<()> {
        with.unlock_minutes = with.passphrase.map(|_| self.minutes());
        let at = format!("/api/vault/requests/{id}/answer");
        let proof = self.proof.get_untracked().unwrap_or_default();
        let done = match proof.is_empty() {
            true => api::write::<SecretAnswered>(Method::POST, &at, &with).await,
            false => api::write_proven(Method::POST, &at, &with, proof).await,
        };
        if self.proof.is_disposed() {
            return done.map(|_| ());
        }
        match done {
            Ok(done) => {
                if let Some(proof) = done.unlock_proof {
                    self.opened(proof);
                }
                // It is over here before the server is asked again.
                self.seen.amend(|it| it.requests.retain(|it| it.id != id));
                self.looks();
                Ok(())
            }
            Err(why) => {
                if is_stale(&why) {
                    self.proof.set(None);
                    self.looks();
                }
                Err(why)
            }
        }
    }
}

/// The passphrase, and for how long: for a form that has other things to say.
#[component]
pub fn Passphrase(
    /// What it opens, or what it is asked for.
    says: Option<Signal<String>>,
    value: RwSignal<String>,
    #[prop(into)] is_wrong: Signal<bool>,
) -> impl IntoView {
    let safe = Safe::using();
    view! {
        <div class="po-pass">
            <label>{says.map(|says| view! { {icon(lu::LuLock)}<span>{says}</span> })}
                <input class="vw-champ-saisie" type="password" autocomplete="current-password" placeholder=tr!("siteChat.secretTray.passphrase")
                    aria-label=tr!("siteChat.secretTray.passphrase") aria-invalid=move || is_wrong.get().then_some("true")
                    prop:value=value on:input=move |event| value.set(event_target_value(&event)) />
            </label>
            <Select label=tr!("session.vaultUnlock.durationLabel") choices=choices(&OPEN_FOR, |it| tr!("siteChat.secretTray.unlockOpen", label = it)) value=safe.minutes />
        </div>
    }
}

/// Opens it here, and says so once it is done.
#[component]
pub fn Opening(
    on_open: Callback<()>,
    /// What follows from it.
    #[prop(into)]
    done: String,
    /// What is around it says already that the safe is locked.
    #[prop(optional)]
    bare: bool,
) -> impl IntoView {
    let safe = Safe::using();
    let passphrase = RwSignal::new(String::new());
    let (busy, is_done) = (RwSignal::new(false), RwSignal::new(false));
    let wrong = RwSignal::new(None::<String>);
    let says = NodeRef::<html::P>::new();
    let submits = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        // What is under it is a form too.
        event.stop_propagation();
        if busy.get_untracked() || passphrase.read_untracked().is_empty() {
            return;
        }
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            let answer = safe.opens(&passphrase.get_untracked()).await;
            // One closed it meanwhile: what would have followed does not.
            if busy.try_set(false).is_some() {
                return;
            }
            match answer {
                Ok(()) => {
                    passphrase.set(String::new());
                    is_done.set(true);
                    on_open.run(());
                }
                Err(why) if is_wrong_passphrase(&why) => {
                    wrong.set(Some(tr!("session.vaultUnlock.wrongPassphrase")));
                }
                Err(why) => {
                    let why = tr!("session.vaultUnlock.failed", reason = why.said());
                    wrong.set(Some(why));
                }
            }
        });
    };
    // The field that one was in is gone: one is on what it gave.
    Effect::new(move |_| {
        if let Some(says) = says.get() {
            let _ = says.focus();
        }
    });
    let done = StoredValue::new(done);
    view! {
        <Show when=move || !is_done.get()
            fallback=move || view! { <p node_ref=says class="po-pass-done" role="status" tabindex="-1">{icon(lu::LuLockOpen)}{done.get_value()}</p> }>
            <form class="po-opening" on:submit=submits aria-busy=move || busy.get().to_string()>
                <Passphrase says=(!bare).then(|| Signal::derive(|| tr!("session.vaultUnlock.locked"))) value=passphrase
                    is_wrong=Signal::derive(move || wrong.read().is_some()) />
                {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
                <div>
                    <button type="submit" class="vw-bouton vw-bouton--primaire vw-bouton--petit" disabled=move || busy.get() || passphrase.read().is_empty()>
                        {move || match busy.get() {
                            true => tr!("session.vaultUnlock.submitting"),
                            false => tr!("session.vaultUnlock.submit"),
                        }}
                    </button>
                    <a class="po-link" href=PAGE rel="external">{tr!("session.vaultUnlock.settings")}</a>
                </div>
            </form>
        </Show>
    }
}
