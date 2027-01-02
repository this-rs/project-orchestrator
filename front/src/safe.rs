//! The safe of the secrets, opened where one is: next to the agent that asks for one, or to the engine whose key is there.
//!
//! The passphrase goes to the server, once, and stays nowhere. What the server gives for it says that whoever is at this
//! page knows it: the page keeps it in its memory, and sends it with what gives something to an agent. Another page, or
//! this one read again, has to ask for the passphrase, even while the safe is open.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::vault::{
    KeepSecret, NewGrant, Reader, SecretAnswer, SecretAnswered, Unlock, Unlocked, VaultSeen, Which,
};
use serde::Serialize;
use uuid::Uuid;

mod forms;

pub use forms::{Entry, Opening, Passphrase, Proven, SecretValue, Typed};

use crate::api::{self, Asked, Failure, encoded};
use crate::reading::{Reading, reading};
use crate::tr;
use crate::ui::{Choice, span};

/// The whole of it.
pub const PAGE: &str = "/next/vault";
/// The shortest passphrase that the server takes to make one.
const PASSPHRASE: usize = 12;
/// A shorter value could not be hidden in what an agent says: the server refuses it.
pub const SHORTEST: usize = 8;

/// How long it stays open, in minutes.
const OPEN_FOR: [i64; 4] = [15, 60, 240, 720];
/// What is proposed: a longer time is chosen each time, and is never what happens by itself.
const USUALLY: i64 = 60;
/// How long what is given can be read, in minutes. The server gives nothing for longer than the last.
pub const GIVEN_FOR: [i64; 4] = [60, 1_440, 10_080, 43_200];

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

/// What is missing before anything can be put in it, or given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lacks {
    /// There is none yet.
    Safe,
    /// It is closed.
    Key,
    /// It is open, and this page does not know who is here.
    Proof,
}

/// `letters`, `digits`, `_`, `-` and `.`: how a secret can be called.
pub fn is_a_name(name: &str) -> bool {
    let is_one = |it: char| it.is_ascii_alphanumeric() || "_.-".contains(it);
    (1..=64).contains(&name.len()) && name.chars().all(is_one)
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
        let now = crate::moment::now_ms();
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

    /// None: nothing is, or it was not read.
    pub fn lacks(self) -> Option<Lacks> {
        let seen = self.seen.ready()?;
        match seen {
            it if it.unavailable.is_some() => None,
            it if !it.initialized => Some(Lacks::Safe),
            _ if self.is_locked() => Some(Lacks::Key),
            _ => self.proof.read().is_none().then_some(Lacks::Proof),
        }
    }

    /// Why nobody can open it here.
    pub fn is_broken(self) -> Option<String> {
        let why = self.seen.ready()?.unavailable?;
        Some(tr!("vault.unavailable", reason = why))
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
        self.enters("/api/vault/unlock", passphrase).await
    }

    /// Opens it, or makes it: the two are the same but for where they are asked.
    async fn enters(self, at: &str, passphrase: &str) -> Asked<()> {
        let with = Unlock {
            passphrase,
            minutes: self.minutes(),
        };
        let given: Unlocked = api::write(Method::POST, at, &with).await?;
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

    /// Closes it now. What was given is kept, and gives nothing until it is opened again.
    pub async fn closes(self) -> Asked<()> {
        api::change(Method::POST, "/api/vault/lock", None::<&()>).await?;
        self.proof.try_set(None);
        self.looks();
        Ok(())
    }

    /// Changes what is in it, or who reads it: with what says that whoever is here knows the passphrase.
    async fn changes(self, method: Method, at: &str, with: Option<&impl Serialize>) -> Asked<()> {
        let proof = self.proof.get_untracked().unwrap_or_default();
        let done = api::change_proven(method, at, with, proof).await;
        if self.proof.is_disposed() {
            return done;
        }
        if done.as_ref().is_err_and(is_stale) {
            self.proof.set(None);
        }
        self.looks();
        done
    }

    /// Puts a secret in it, or another value under the same name.
    pub async fn keeps(self, name: &str, with: &KeepSecret<'_>) -> Asked<()> {
        let at = format!("/api/vault/secrets/{}", encoded(name));
        self.changes(Method::PUT, &at, Some(with)).await
    }

    pub async fn drops(self, name: &str) -> Asked<()> {
        let at = format!("/api/vault/secrets/{}", encoded(name));
        self.changes(Method::DELETE, &at, None::<&()>).await
    }

    /// Lets somebody read what is in it.
    pub async fn lets(self, with: &NewGrant) -> Asked<()> {
        self.changes(Method::POST, "/api/vault/grants", Some(with))
            .await
    }

    /// Lets the server read `name` to reach this engine with it.
    pub async fn lets_engine(self, engine: &str, name: &str, minutes: i64) -> Asked<()> {
        let with = NewGrant {
            secrets: Which::Names(vec![name.to_string()]),
            scope: Reader::Provider(engine.to_string()),
            minutes,
            note: None,
        };
        self.lets(&with).await
    }

    /// Makes it, or opens it, with what was typed, when it has to be. False: it was not, and the form says why.
    pub async fn takes(self, typed: Typed) -> bool {
        let Some(lacks) = untrack(|| self.lacks()) else {
            return true;
        };
        let at = match typed.is_ready(lacks) {
            Err(why) => {
                typed.wrong.set(Some(why));
                return false;
            }
            Ok(()) if lacks == Lacks::Safe => "/api/vault/init",
            Ok(()) => "/api/vault/unlock",
        };
        let answer = self.enters(at, &typed.passphrase.get_untracked()).await;
        if typed.wrong.is_disposed() {
            return false;
        }
        match answer {
            Ok(()) => {
                typed.passphrase.set(String::new());
                typed.again.set(String::new());
                true
            }
            Err(why) => {
                typed.wrong.set(Some(match is_wrong_passphrase(&why) {
                    true => tr!("session.vaultUnlock.wrongPassphrase"),
                    false => tr!("session.vaultUnlock.failed", reason = why.said()),
                }));
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_secret_is_called_as_the_server_lets_it() {
        for name in ["deepseek", "SSH_key-2.old", "a"] {
            assert!(is_a_name(name), "{name}");
        }
        for name in ["", "two words", "clé", "a/b", &"x".repeat(65)] {
            assert!(!is_a_name(name), "{name}");
        }
    }
}
