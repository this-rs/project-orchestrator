//! What one types to open the safe, or to make it.

use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;

use super::{Lacks, OPEN_FOR, PAGE, PASSPHRASE, Safe, choices, is_wrong_passphrase};
use crate::api::Asked;
use crate::tr;
use crate::ui::{Form, Select, icon, unique};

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
    let is_there = window().location().pathname().is_ok_and(|it| it == PAGE);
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
                    {(!is_there).then(|| view! { <a class="po-link" href=PAGE>{tr!("session.vaultUnlock.settings")}</a> })}
                </div>
            </form>
        </Show>
    }
}

/// What is typed for the safe in a form that does something else with it: one press opens it, and does the rest.
#[derive(Clone, Copy)]
pub struct Typed {
    pub(super) passphrase: RwSignal<String>,
    /// The same again, when it is chosen.
    pub(super) again: RwSignal<String>,
    pub(super) wrong: RwSignal<Option<String>>,
}

impl Typed {
    /// In a form that opens: the safe is read, for it may be open already.
    pub fn here() -> Self {
        Safe::using().looks();
        Self {
            passphrase: RwSignal::new(String::new()),
            again: RwSignal::new(String::new()),
            wrong: RwSignal::new(None),
        }
    }

    /// Whether it is worth sending: what cannot be right is said here.
    pub(super) fn is_ready(&self, lacks: Lacks) -> Result<(), String> {
        let (typed, again) = (
            self.passphrase.read_untracked(),
            self.again.read_untracked(),
        );
        match lacks {
            Lacks::Safe if typed.chars().count() < PASSPHRASE => Err(tr!("front.vault.tooShort")),
            Lacks::Safe if *typed != *again => Err(tr!("vault.create.mismatch")),
            Lacks::Key | Lacks::Proof if typed.is_empty() => Err(tr!("front.vault.typePassphrase")),
            _ => Ok(()),
        }
    }
}

/// The fields of the safe, when something has to be typed for it. Nothing when it is open.
#[component]
pub fn Entry(typed: Typed) -> impl IntoView {
    let safe = Safe::using();
    let lacks = Memo::new(move |_| safe.lacks());
    let broken = Memo::new(move |_| safe.is_broken());
    let is_wrong = Signal::derive(move || typed.wrong.read().is_some());
    let field = move |label: String, value: RwSignal<String>| {
        view! {
            <label><span>{label.clone()}</span>
                <input class="vw-champ-saisie" type="password" autocomplete="new-password" aria-label=label
                    aria-invalid=move || is_wrong.get().then_some("true")
                    prop:value=value on:input=move |event| value.set(event_target_value(&event)) />
            </label>
        }
    };
    let asks = move || match lacks.get()? {
        Lacks::Safe => Some(
            view! {
                <p class="po-hint">{tr!("vault.create.description")}</p>
                <div class="po-pass po-pass--new">
                    {field(tr!("vault.create.passphrase"), typed.passphrase)}
                    {field(tr!("vault.create.confirm"), typed.again)}
                </div>
            }
            .into_any(),
        ),
        lacks => {
            let says = move || match lacks {
                Lacks::Proof => tr!("front.vault.sayWho"),
                _ => tr!("front.vault.isLocked"),
            };
            Some(view! { <Passphrase says=Some(Signal::derive(says)) value=typed.passphrase is_wrong=is_wrong /> }.into_any())
        }
    };
    view! {
        {move || broken.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        <Show when=move || lacks.get().is_some()>
            <fieldset class="po-entry">
                <legend>{icon(lu::LuKeyRound)}{tr!("vault.title")}</legend>
                {asks}
                {move || typed.wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
            </fieldset>
        </Show>
    }
}

/// Something that asks who is here: what it does, the passphrase when it is needed, and the button.
#[component]
pub fn Proven<D, F>(
    #[prop(into)] title: String,
    /// What happens then.
    #[prop(into)]
    says: String,
    #[prop(into)] save: String,
    open: RwSignal<bool>,
    does: D,
    on_done: Callback<()>,
) -> impl IntoView
where
    D: Fn() -> F + Clone + Send + 'static,
    F: Future<Output = Asked<()>> + 'static,
{
    let safe = Safe::using();
    let typed = Typed::here();
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let save_it = move || {
        busy.set(true);
        wrong.set(None);
        let does = does.clone();
        leptos::task::spawn_local(async move {
            let answer = match safe.takes(typed).await {
                true => Some(does().await),
                false => None,
            };
            if busy.try_set(false).is_some() {
                return;
            }
            match answer {
                Some(Ok(())) => {
                    on_done.run(());
                    open.set(false);
                }
                Some(Err(why)) => wrong.set(Some(why.said())),
                None => {}
            }
        });
    };
    view! {
        <Form title=title save=save open=open busy=busy on_save=save_it>
            <p>{says}</p>
            <Entry typed=typed />
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}

/// A secret that one types: it is not seen, unless one asks to see it. It goes in the safe, and never comes back.
#[component]
pub fn SecretValue(
    #[prop(into)] label: String,
    value: RwSignal<String>,
    error: RwSignal<Option<String>>,
    /// It may have several lines, as the key of a machine has.
    #[prop(optional)]
    lines: bool,
    #[prop(optional)] autofocus: bool,
) -> impl IntoView {
    let id = unique("secret");
    let shows = RwSignal::new(false);
    let drawing = move || match shows.get() {
        true => (tr!("siteChat.secretTray.hideValue"), lu::LuEyeOff),
        false => (tr!("siteChat.secretTray.showValue"), lu::LuEye),
    };
    let types = move |event: web_sys::Event| {
        error.set(None);
        value.set(event_target_value(&event));
    };
    let is_wrong = move || error.read().is_some().then_some("true");
    let field = match lines {
        true => view! {
            <textarea id=id.clone() class="vw-champ-saisie po-area" class:po-masked=move || !shows.get() rows=5 dir="ltr"
                autocomplete="off" autocapitalize="off" spellcheck="false" autofocus=autofocus aria-invalid=is_wrong
                prop:value=value on:input=types></textarea>
        }
        .into_any(),
        false => view! {
            <input id=id.clone() class="vw-champ-saisie" type=move || if shows.get() { "text" } else { "password" } dir="ltr"
                autocomplete="off" autocapitalize="off" spellcheck="false" autofocus=autofocus aria-invalid=is_wrong
                prop:value=value on:input=types />
        }
        .into_any(),
    };
    view! {
        <div class="vw-champ" class=("vw-champ--ko", move || error.read().is_some())>
            <label class="vw-champ-label" for=id>{label}</label>
            <div class="po-secret-value">
                {field}
                <button type="button" class="po-icon-button" aria-label=move || drawing().0 title=move || drawing().0
                    on:click=move |_| shows.update(|it| *it = !*it)>{move || icon(drawing().1)}</button>
            </div>
            {move || error.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </div>
    }
}
