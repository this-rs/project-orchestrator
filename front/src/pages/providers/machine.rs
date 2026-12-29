//! Claude Code on another machine: where it is, and the key that the machine shows, which somebody compares before anything
//! is sent there.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::providers::{HostKey, Instance, Machine, WhichMachine};

use super::rules::{port, wrong_host, wrong_host_key, wrong_user};
use super::said;
use crate::api;
use crate::pages::parts::filled;
use crate::tr;
use crate::ui::{Field, TextArea};

type Wrong = RwSignal<Option<String>>;

/// The port of ssh, where nobody says another.
pub const USUAL: u16 = 22;

/// What is typed of a machine.
#[derive(Clone, Copy)]
pub struct Place {
    host: RwSignal<String>,
    user: RwSignal<String>,
    port: RwSignal<String>,
    folder: RwSignal<String>,
    /// What it shows of itself.
    key: RwSignal<String>,
    /// What one compares, once the server read it.
    fingerprint: RwSignal<String>,
    /// Somebody said that it is that of the machine.
    compared: RwSignal<bool>,
    trust: RwSignal<bool>,
    /// The machine whose key is known already: while it is the one that is typed, its key stays.
    known: StoredValue<Option<(String, u16)>>,
    no_host: Wrong,
    no_user: Wrong,
    no_port: Wrong,
    no_folder: Wrong,
    no_key: Wrong,
}

impl Place {
    pub fn new() -> Self {
        let text = || RwSignal::new(String::new());
        let none = || RwSignal::new(None);
        Self {
            host: text(),
            user: text(),
            port: text(),
            folder: text(),
            key: text(),
            fingerprint: text(),
            compared: RwSignal::new(false),
            trust: RwSignal::new(false),
            known: StoredValue::new(None),
            no_host: none(),
            no_user: none(),
            no_port: none(),
            no_folder: none(),
            no_key: none(),
        }
    }

    pub fn of(it: &Instance) -> Self {
        let place = Self::new();
        let host = it.host.clone().unwrap_or_default();
        let port = it.ssh_port.map(|it| it.to_string()).unwrap_or_default();
        if let Some(fingerprint) = &it.host_key_fingerprint {
            let port = it.ssh_port.unwrap_or(USUAL);
            place.known.set_value(Some((host.clone(), port)));
            place.fingerprint.set(fingerprint.clone());
        }
        place.host.set(host);
        place.port.set(port);
        place.user.set(it.ssh_user.clone().unwrap_or_default());
        place.folder.set(it.remote_cwd.clone().unwrap_or_default());
        place.trust.set(it.allow_trust);
        place
    }

    /// Its key was compared before, and it is the same machine.
    fn is_known(self) -> bool {
        let (host, port) = (self.host.read(), port(&self.port.read()));
        let port = port.ok().map(|it| it.unwrap_or(USUAL));
        self.known.with_value(|known| {
            let known = known.as_ref();
            known.is_some_and(|it| it.0 == host.trim() && Some(it.1) == port)
        })
    }

    /// None: something is missing, and its field says what.
    pub fn says(self) -> Option<Machine> {
        let host = filled(self.host).unwrap_or_default();
        self.no_host.set(wrong_host(&host));
        let user = filled(self.user);
        self.no_user.set(user.as_deref().and_then(wrong_user));
        let port = port(&self.port.read_untracked());
        self.no_port.set(port.clone().err());
        let folder = filled(self.folder);
        self.no_folder
            .set(folder.is_none().then(|| tr!("front.engines.noFolder")));
        let host_key = match untrack(|| self.is_known()) {
            true => None,
            false => Some(filled(self.key).unwrap_or_default()),
        };
        self.no_key.set(host_key.as_deref().and_then(|key| {
            let is_compared = || self.compared.get_untracked();
            wrong_host_key(key)
                .or_else(|| (!is_compared()).then(|| tr!("providerAdmin.remote.confirmFirst")))
        }));
        let all = [
            self.no_host,
            self.no_user,
            self.no_port,
            self.no_folder,
            self.no_key,
        ];
        if all.iter().any(|it| it.read_untracked().is_some()) {
            return None;
        }
        Some(Machine {
            host,
            ssh_user: user,
            ssh_port: port.ok()?,
            host_key,
            remote_cwd: folder?,
            allow_trust: self.trust.get_untracked(),
        })
    }
}

#[component]
pub fn PlaceFields(place: Place) -> impl IntoView {
    let known = Memo::new(move |_| place.is_known());
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    // Another machine shows another key: what was compared is not that of this one.
    Effect::watch(
        move || (place.host.get(), place.port.get()),
        move |_, _, _| {
            if !untrack(|| known.get()) {
                place.key.set(String::new());
                place.fingerprint.set(String::new());
                place.compared.set(false);
            }
        },
        false,
    );
    let asks = move |_| {
        let host = filled(place.host).unwrap_or_default();
        let port = port(&place.port.read_untracked());
        place.no_host.set(wrong_host(&host));
        place.no_port.set(port.clone().err());
        let (None, Ok(ssh_port)) = (wrong_host(&host), port) else {
            return;
        };
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            let with = WhichMachine {
                host: &host,
                ssh_port,
            };
            let at = "/api/chat/providers/ssh-host-key";
            let answer = api::write::<HostKey>(Method::POST, at, &with).await;
            if busy.try_set(false).is_some() {
                return;
            }
            match answer {
                Ok(it) => {
                    place.key.set(it.host_key);
                    place.fingerprint.set(it.host_key_fingerprint);
                    place.compared.set(false);
                    place.no_key.set(None);
                }
                Err(why) => wrong.set(Some(said(&why))),
            }
        });
    };
    let shown = move || {
        let fingerprint = place.fingerprint.get();
        if known.get() {
            return view! {
                <p>{tr!("providerAdmin.remote.pinned")}" "<code dir="ltr">{fingerprint}</code></p>
            }
            .into_any();
        }
        let compares = move |event: web_sys::Event| {
            place.no_key.set(None);
            place.compared.set(event_target_checked(&event));
        };
        view! {
            <button type="button" class="vw-bouton vw-bouton--petit" disabled=busy on:click=asks>{tr!("providerAdmin.remote.fetchKey")}</button>
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
            <TextArea label=tr!("providerAdmin.remote.publicKey") value=place.key rows=2 hint="ssh-ed25519 AAAA…" />
            {move || {
                let fingerprint = place.fingerprint.get();
                (!fingerprint.is_empty()).then(|| view! {
                    <p>{tr!("providerAdmin.remote.fingerprint")}" "<code dir="ltr">{fingerprint}</code></p>
                })
            }}
            <label class="po-box"><input type="checkbox" prop:checked=place.compared on:change=compares />
                <span>{tr!("providerAdmin.remote.confirmFingerprint")}</span></label>
            {move || place.no_key.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        }
        .into_any()
    };
    view! {
        <div class="po-form-pair">
            <Field label=tr!("providerAdmin.remote.machine") value=place.host error=place.no_host hint="build.lan" />
            <Field label=tr!("providerAdmin.remote.user") value=place.user error=place.no_user />
        </div>
        <div class="po-form-pair">
            <Field label=tr!("providerAdmin.remote.cwd") value=place.folder error=place.no_folder hint="/home/me/projects" />
            <Field label=tr!("providerAdmin.remote.port") value=place.port error=place.no_port hint="22" />
        </div>
        <fieldset class="po-entry">
            <legend>{tr!("providerAdmin.remote.hostKeyLegend")}</legend>
            <p class="po-hint">{tr!("providerAdmin.remote.hostKeyIntro")}</p>
            {shown}
        </fieldset>
        <label class="po-box"><input type="checkbox" prop:checked=place.trust
            on:change=move |event| place.trust.set(event_target_checked(&event)) />
            <span>{tr!("providerAdmin.remote.allowTrust")}
                <Show when=move || place.trust.get()><small>{tr!("providerAdmin.remote.trustWarning")}</small></Show>
            </span></label>
    }
}
