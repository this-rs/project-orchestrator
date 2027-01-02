//! To put a secret in the safe, or another value in the place of one. It is typed, sent, and never read again.

use leptos::prelude::*;
use po_contract::vault::{KeepSecret, SecretKept};

use crate::pages::parts::filled;
use crate::safe::{Entry, SHORTEST, Safe, SecretValue, Typed, is_a_name};
use crate::tr;
use crate::ui::{Field, Form, use_notices};

#[component]
pub fn Write(
    /// The one whose value is replaced. None: it is new.
    was: Option<SecretKept>,
    open: RwSignal<bool>,
) -> impl IntoView {
    let (safe, notices) = (Safe::using(), use_notices());
    let typed = Typed::here();
    let text = |it: Option<String>| RwSignal::new(it.unwrap_or_default());
    let name = text(was.as_ref().map(|it| it.name.clone()));
    let about = text(was.as_ref().and_then(|it| it.description.clone()));
    let value = text(None);
    let (no_name, no_value) = (RwSignal::new(None), RwSignal::new(None));
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let is_new = was.is_none();
    let save = move || {
        let called = filled(name).unwrap_or_default();
        let there = safe.seen.known().unwrap_or_default().secrets;
        let is_there = there.iter().any(|it| it.name == called);
        no_name.set(match () {
            _ if !is_a_name(&called) => Some(tr!("vault.secrets.nameInvalid")),
            _ if is_new && is_there => Some(tr!("front.vault.nameTaken", name = called.clone())),
            _ => None,
        });
        // As the server counts it. What is around a key is a part of it: nothing is cut.
        let is_short = value.read_untracked().chars().count() < SHORTEST;
        no_value.set(is_short.then(|| tr!("front.vault.shortValue")));
        if is_short || no_name.read_untracked().is_some() {
            return;
        }
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            if !safe.takes(typed).await {
                busy.try_set(false);
                return;
            }
            let (value_typed, about) = (value.get_untracked(), filled(about));
            let with = KeepSecret {
                value: &value_typed,
                description: about.as_deref(),
            };
            let done = safe.keeps(&called, &with).await;
            if busy.try_set(false).is_some() {
                return;
            }
            match done {
                Ok(()) => {
                    value.set(String::new());
                    notices.done(tr!("front.vault.kept", name = called));
                    open.set(false);
                }
                Err(why) => wrong.set(Some(why.said())),
            }
        });
    };
    let title = match &was {
        None => tr!("front.vault.add"),
        Some(it) => tr!("front.vault.replaceOf", name = it.name.clone()),
    };
    view! {
        <Form title=title save=tr!("vault.secrets.save") open=open busy=busy on_save=save>
            {is_new.then(|| view! {
                <Field label=tr!("vault.secrets.nameLabel") value=name error=no_name hint="deepseek" autofocus=true />
            })}
            <SecretValue label=tr!("vault.secrets.valueLabel") value=value error=no_value lines=true autofocus=!is_new />
            <p class="po-hint">{tr!("vault.secrets.sshHint")}</p>
            <Field label=tr!("vault.secrets.descLabel") value=about hint=tr!("vault.secrets.descPlaceholder") />
            <Entry typed=typed />
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}
