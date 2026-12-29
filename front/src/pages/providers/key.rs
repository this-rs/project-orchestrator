//! Where the key of an engine is: typed here, and put in the safe; in it already; in a variable of the server; or nowhere.
//!
//! What is typed goes to the safe and nowhere else. The instance has its name, and a grant lets the server read it for
//! this engine alone, for a while.

use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::providers::{Instance, Patch};
use po_contract::vault::KeepSecret;

use super::at;
use super::rules::{By, KeyAt, by, keys_of, wrong_variable};
use crate::api::{self, Failure};
use crate::pages::parts::filled;
use crate::safe::{self, Entry, GIVEN_FOR, Safe, SecretValue, Typed};
use crate::tr;
use crate::ui::{Choice, Field, Form, Select};

type Wrong = RwSignal<Option<String>>;

/// What is typed for the key of an engine.
#[derive(Clone, Copy)]
pub struct Key {
    safe: Safe,
    /// Where it is, by its word on the wire.
    at: RwSignal<String>,
    value: RwSignal<String>,
    /// How a new one is called in the safe. Empty: as the engine is.
    pub name: RwSignal<String>,
    /// The one that is chosen in it.
    kept: RwSignal<String>,
    variable: RwSignal<String>,
    minutes: RwSignal<String>,
    pub typed: Typed,
    no_value: Wrong,
    no_name: Wrong,
    no_choice: Wrong,
    no_variable: Wrong,
}

impl Key {
    pub fn new(at: KeyAt) -> Self {
        let text = |it: &str| RwSignal::new(it.to_string());
        let none = || RwSignal::new(None);
        Self {
            safe: Safe::using(),
            at: text(at.wire()),
            value: text(""),
            name: text(""),
            kept: text(""),
            variable: text(""),
            // For as long as the server lets it: whoever plugs one in uses it for more than an hour.
            minutes: RwSignal::new(GIVEN_FOR[3].to_string()),
            typed: Typed::here(),
            no_value: none(),
            no_name: none(),
            no_choice: none(),
            no_variable: none(),
        }
    }

    /// The one that an instance has now.
    pub fn of(it: &Instance) -> Self {
        let (at, name) = match it.credential_ref.split_once(':') {
            Some(("vault", name)) => (KeyAt::New, name),
            Some(("env", name)) => (KeyAt::Variable, name),
            _ => (keys_of(&it.kind)[0], ""),
        };
        let key = Self::new(at);
        match at {
            KeyAt::Variable => key.variable.set(name.to_string()),
            _ => {
                key.name.set(name.to_string());
                key.kept.set(name.to_string());
            }
        }
        key
    }

    pub fn starts_at(self, at: KeyAt) {
        self.at.set(at.wire().to_string());
    }

    pub fn is_at(self) -> KeyAt {
        KeyAt::of(&self.at.read())
    }

    fn uses_the_safe(self) -> bool {
        matches!(untrack(|| self.is_at()), KeyAt::New | KeyAt::Safe)
    }

    /// The reference that the instance keeps. None: something is missing, and its field says what.
    ///
    /// `replaces`: a key of this name may be in the safe already, and this one takes its place.
    pub fn reference(self, engine: &str, replaces: bool) -> Option<String> {
        match untrack(|| self.is_at()) {
            KeyAt::Nowhere => Some("none".to_string()),
            KeyAt::Variable => {
                let name = filled(self.variable).unwrap_or_default();
                let wrong = wrong_variable(&name);
                self.no_variable.set(wrong.clone());
                wrong.is_none().then(|| format!("env:{name}"))
            }
            KeyAt::Safe => {
                let chosen = filled(self.kept);
                let why = || tr!("providerWizard.keyErrors.chooseVault");
                self.no_choice.set(chosen.is_none().then(why));
                Some(format!("vault:{}", chosen?))
            }
            KeyAt::New => {
                let length = self.value.read_untracked().trim().chars().count();
                self.no_value.set(match length {
                    0 => Some(tr!("providerWizard.keyErrors.required")),
                    1..safe::SHORTEST => Some(tr!("front.vault.shortValue")),
                    _ => None,
                });
                let name = filled(self.name).unwrap_or_else(|| engine.to_string());
                let there = self.safe.seen.known().unwrap_or_default().secrets;
                let is_there = there.iter().any(|it| it.name == name);
                self.no_name.set(match () {
                    // Nobody said yet how the engine is called: that is said where it is asked.
                    _ if name.is_empty() => None,
                    _ if !safe::is_a_name(&name) => Some(tr!("vault.secrets.nameInvalid")),
                    _ if is_there && !replaces => Some(tr!("front.engines.nameTaken", name = name)),
                    _ => None,
                });
                let fits = length >= safe::SHORTEST && self.no_name.read_untracked().is_none();
                fits.then(|| format!("vault:{name}"))
            }
        }
    }

    /// Opens the safe, when it has to be. False: it is not, and the form says why.
    pub async fn opens(self) -> bool {
        !self.uses_the_safe() || self.safe.takes(self.typed).await
    }

    /// Something is wrong in what is folded.
    pub fn is_wrong_inside(self) -> bool {
        self.no_name.read_untracked().is_some()
    }

    /// Puts it in the safe, when it is new, and lets the server read it for this engine.
    pub async fn gives(self, engine: &str, reference: &str) -> Result<(), Failure> {
        let Some(name) = reference.strip_prefix("vault:") else {
            return Ok(());
        };
        let is_new =
            untrack(|| self.is_at()) == KeyAt::New && !self.value.read_untracked().is_empty();
        if is_new {
            let note = tr!("providerWizard.stop.secretNote", id = engine);
            // A key of several lines ends with one, and the programs that read it want it so.
            let typed = self.value.get_untracked();
            let value = match typed.trim() {
                lines if lines.contains('\n') => format!("{lines}\n"),
                line => line.to_string(),
            };
            let with = KeepSecret {
                value: &value,
                description: Some(&note),
            };
            self.safe.keeps(name, &with).await?;
            // It is there: it is not kept here any longer, and what is asked again after a failure is the one of the safe.
            self.value.try_set(String::new());
            self.kept.try_set(name.to_string());
            self.at.try_set(KeyAt::Safe.wire().to_string());
        }
        let minutes = self.minutes.try_get_untracked();
        let minutes = minutes.and_then(|it| it.parse().ok());
        self.safe
            .lets_engine(engine, name, minutes.unwrap_or(GIVEN_FOR[3]))
            .await
    }
}

/// What one has to say of the key of an engine of this kind.
#[component]
pub fn KeyFields(key: Key, #[prop(into)] kind: Signal<String>) -> impl IntoView {
    let safe = key.safe;
    let places = Signal::derive(move || {
        let places = keys_of(&kind.read()).iter();
        let choice = |it: &KeyAt| Choice::new(it.wire(), it.says());
        places.map(choice).collect::<Vec<_>>()
    });
    let is_machine = Memo::new(move |_| by(&kind.read()) == By::Machine);
    let at = Memo::new(move |_| key.is_at());
    let names = Signal::derive(move || {
        let kept = safe.seen.ready().unwrap_or_default().secrets.into_iter();
        let kept = kept.map(|it| Choice::new(it.name.clone(), it.name));
        let first = Choice::new("", tr!("providerAdmin.form.chooseKey"));
        std::iter::once(first).chain(kept).collect::<Vec<_>>()
    });
    let hint = move || match at.get() {
        KeyAt::New if is_machine.get() => tr!("providerAdmin.remote.keyHint"),
        KeyAt::New => tr!("providerWizard.step2.apiKeyHelp"),
        KeyAt::Nowhere if *kind.read() == "acp" => tr!("providerWizard.step2.noneAcp"),
        at => at.hint(),
    };
    let field = move || {
        match at.get() {
        KeyAt::New => {
            let label = match is_machine.get() {
                true => tr!("front.engines.sshKey"),
                false => tr!("providerWizard.step2.apiKey"),
            };
            view! { <SecretValue label=label value=key.value error=key.no_value lines=is_machine.get() /> }.into_any()
        }
        KeyAt::Safe => view! {
            <div>
                <Select label=tr!("providerAdmin.form.vaultKey") choices=names value=key.kept titled=true />
                {move || key.no_choice.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
            </div>
        }
        .into_any(),
        KeyAt::Variable => view! {
            <Field label=tr!("providerAdmin.form.envName") value=key.variable error=key.no_variable hint="DEEPSEEK_API_KEY" />
        }
        .into_any(),
        KeyAt::Nowhere => ().into_any(),
    }
    };
    let uses_the_safe = move || matches!(at.get(), KeyAt::New | KeyAt::Safe);
    view! {
        <div class="po-form-pair">
            <Show when=move || { places.read().len() > 1 }>
                <Select label=tr!("providerWizard.step2.whereLegend") choices=places value=key.at titled=true />
            </Show>
            {field}
        </div>
        <p class="po-hint">{hint}</p>
        <Show when=uses_the_safe><Entry typed=key.typed /></Show>
    }
}

/// How a new one is called in the safe, and for how long it is read: what is proposed is right most of the time.
#[component]
pub fn KeyRest(
    key: Key,
    /// How the engine is called: a new key has its name, until one says another.
    #[prop(into)]
    engine: Signal<String>,
) -> impl IntoView {
    let at = Memo::new(move |_| key.is_at());
    move || {
        let is_new = match at.get() {
            KeyAt::New => true,
            KeyAt::Safe => false,
            _ => return None,
        };
        let named = move || {
            view! { <Field label=tr!("providerWizard.step2.secretName") value=key.name error=key.no_name hint=engine.get_untracked() /> }
        };
        Some(view! {
            <div class="po-form-pair">
                {is_new.then(named)}
                <Select label=tr!("front.engines.readFor") titled=true value=key.minutes
                    choices=safe::choices(&GIVEN_FOR, |it| it) />
            </div>
            <p class="po-hint">{tr!("providerWizard.step2.grantHelp")}</p>
        })
    }
}

/// Another key for one that is there, or the same for longer.
#[component]
pub fn ChangeKey(
    it: Instance,
    /// The one that it has is let read again.
    again: bool,
    open: RwSignal<bool>,
    on_done: Callback<()>,
) -> impl IntoView {
    let key = Key::of(&it);
    if again {
        key.starts_at(KeyAt::Safe);
    }
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let (kind, engine) = (it.kind.clone(), it.id.clone());
    let was = StoredValue::new(it);
    let save = move || {
        let it = was.get_value();
        let Some(reference) = key.reference(&it.id, true) else {
            return;
        };
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            if !key.opens().await {
                busy.try_set(false);
                return;
            }
            let changes = async {
                // The grant names the key that the instance has: the instance first.
                if reference != it.credential_ref {
                    let patch = Patch {
                        credential_ref: Some(reference.clone()),
                        ..Patch::default()
                    };
                    api::change(Method::PATCH, &at(&it.id), Some(&patch)).await?;
                }
                key.gives(&it.id, &reference).await
            };
            let done = changes.await;
            if busy.try_set(false).is_some() {
                return;
            }
            // Even when it failed on the way: the instance may have another key.
            on_done.run(());
            match done {
                Ok(()) => open.set(false),
                Err(why) => wrong.set(Some(super::said(&why))),
            }
        });
    };
    let name = StoredValue::new(was.with_value(|it| it.credential_ref.clone()));
    let title = match again {
        true => tr!("front.engines.letRead"),
        false => tr!("front.engines.changeKey"),
    };
    // Where it goes is what the projects said yes to, and with which key.
    let moves = move || {
        let is_same = match key.is_at() {
            KeyAt::New => {
                let typed = key.name.read();
                let typed = match typed.trim() {
                    "" => was.with_value(|it| it.id.clone()),
                    typed => typed.to_string(),
                };
                format!("vault:{typed}")
            }
            KeyAt::Safe => format!("vault:{}", key.kept.read()),
            KeyAt::Variable => format!("env:{}", key.variable.read().trim()),
            KeyAt::Nowhere => "none".to_string(),
        } == *name.read_value();
        (!is_same).then(
            || view! { <p class="po-hint po-tone--warning">{tr!("providerAdmin.form.keyRefChange")}</p> },
        )
    };
    view! {
        <Form title=title save=tr!("providerAdmin.ui.save") open=open busy=busy on_save=save>
            <KeyFields key=key kind=Signal::stored(kind) />
            <KeyRest key=key engine=Signal::stored(engine) />
            {moves}
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}
