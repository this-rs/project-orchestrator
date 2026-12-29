//! To let somebody read a secret, for a while: the agents of a project, every agent, or the server itself for an engine.

use leptos::prelude::*;
use po_contract::engines::Engine;
use po_contract::vault::{NewGrant, Reader, Which};
use po_contract::workspaces::ProjectSeen;

use super::Known;
use crate::api::{self, Asked};
use crate::pages::parts::filled;
use crate::reading::reading;
use crate::safe::{Entry, GIVEN_FOR, Safe, Typed, choices};
use crate::tr;
use crate::ui::{Choice, Field, Form, Select, use_notices};

/// All of them. No secret can have this name.
const ALL: &str = "*";
const PROJECT: &str = "project";
const ANYWHERE: &str = "anywhere";
const ENGINE: &str = "provider";
/// How many projects are read at once.
const AT_ONCE: usize = 100;

/// Some of them, and whether there are others.
#[derive(serde::Deserialize)]
struct Part {
    items: Vec<ProjectSeen>,
    has_more: bool,
}

/// Every project of the server: one chooses among all of them.
async fn projects() -> Asked<Vec<ProjectSeen>> {
    let mut all = Vec::new();
    loop {
        let at = format!(
            "/api/projects?sort_by=name&sort_order=asc&limit={AT_ONCE}&offset={}",
            all.len()
        );
        let page: Part = api::get(&at).await?;
        let is_last = !page.has_more || page.items.is_empty();
        all.extend(page.items);
        if is_last {
            return Ok(all);
        }
    }
}

/// The secret that opens this engine, when it is in the safe.
fn key_of(engine: &Engine) -> Option<&str> {
    engine.credential.strip_prefix("vault:")
}

#[component]
pub fn Give(
    /// The one that it is about. None: one chooses.
    name: Option<String>,
    engines: Known,
    open: RwSignal<bool>,
) -> impl IntoView {
    let (safe, notices) = (Safe::using(), use_notices());
    let typed = Typed::here();
    let text = |it: &str| RwSignal::new(it.to_string());
    let (which, to) = (text(name.as_deref().unwrap_or_default()), text(PROJECT));
    let (project, engine, note) = (text(""), text(""), text(""));
    // A day: whoever lets agents read something comes back to it.
    let minutes = RwSignal::new(GIVEN_FOR[1].to_string());
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));

    let projects = reading(projects);
    let is_engine = Memo::new(move |_| *to.read() == ENGINE);
    let secrets = Signal::derive(move || {
        let mut all = vec![Choice::new("", tr!("vault.grants.chooseSecret"))];
        if !is_engine.get() {
            all.push(Choice::new(ALL, tr!("vault.grants.allSecrets")));
        }
        let kept = safe.seen.ready().unwrap_or_default().secrets.into_iter();
        all.extend(kept.map(|it| Choice::new(it.name.clone(), it.name)));
        all
    });
    // The server reads for an engine the key that the engine has, and no other.
    let its_engines = Signal::derive(move || {
        let known = engines.ready().map(|it| it.providers).unwrap_or_default();
        let which = which.read();
        let known = known.into_iter().filter(|it| {
            let key = key_of(it);
            key.is_some() && (which.is_empty() || *which == ALL || key == Some(which.as_str()))
        });
        let first = Choice::new("", tr!("vault.grants.chooseInstance"));
        std::iter::once(first)
            .chain(known.map(|it| Choice::new(it.id, it.label)))
            .collect::<Vec<_>>()
    });
    Effect::watch(
        move || engine.get(),
        move |id, _, _| {
            let known = engines.known().map(|it| it.providers).unwrap_or_default();
            let known = known.iter().find(|it| it.id == *id);
            if let Some(key) = known.and_then(key_of) {
                which.set(key.to_string());
            }
        },
        false,
    );
    Effect::watch(
        move || to.get(),
        move |to, _, _| {
            if *to == ENGINE && *which.read_untracked() == ALL {
                which.set(String::new());
            }
        },
        false,
    );
    let readers = vec![
        Choice::new(PROJECT, tr!("front.vault.toProject")),
        Choice::new(ENGINE, tr!("front.vault.toEngine")),
        Choice::new(ANYWHERE, tr!("vault.grants.scopeAnywhere")),
    ];
    let its_projects = Signal::derive(move || {
        let known = projects.ready().unwrap_or_default().into_iter();
        let first = Choice::new("", tr!("front.vault.chooseProject"));
        std::iter::once(first)
            .chain(known.map(|it| Choice::new(it.slug, it.name)))
            .collect::<Vec<_>>()
    });
    let whom = move || {
        match &**to.read() {
        PROJECT => view! { <Select label=tr!("providerWizard.projectStep.project") choices=its_projects value=project titled=true /> }.into_any(),
        ENGINE => view! { <Select label=tr!("providerWizard.summary.provider") choices=its_engines value=engine titled=true /> }.into_any(),
        _ => ().into_any(),
    }
    };
    let hint = move || match &**to.read() {
        ENGINE => tr!("vault.grants.providerNote"),
        ANYWHERE => tr!("front.vault.everywhereSays"),
        _ => tr!("front.vault.projectSays"),
    };
    let asked = move || {
        let secrets = match &**which.read_untracked() {
            "" => return Err(tr!("front.vault.noSecret")),
            ALL => Which::All,
            name => Which::Names(vec![name.to_string()]),
        };
        let scope = match &**to.read_untracked() {
            ANYWHERE => Reader::Anywhere,
            ENGINE => Reader::Provider(filled(engine).ok_or_else(|| tr!("front.vault.noEngine"))?),
            _ => Reader::Project(filled(project).ok_or_else(|| tr!("front.vault.noProject"))?),
        };
        Ok(NewGrant {
            secrets,
            scope,
            minutes: minutes.read_untracked().parse().unwrap_or(GIVEN_FOR[1]),
            note: filled(note),
        })
    };
    let save = move || {
        let with = match asked() {
            Ok(with) => with,
            Err(why) => return wrong.set(Some(why)),
        };
        busy.set(true);
        wrong.set(None);
        leptos::task::spawn_local(async move {
            if !safe.takes(typed).await {
                busy.try_set(false);
                return;
            }
            let done = safe.lets(&with).await;
            if busy.try_set(false).is_some() {
                return;
            }
            match done {
                Ok(()) => {
                    notices.done(tr!("front.vault.given"));
                    open.set(false);
                }
                Err(why) => wrong.set(Some(why.said())),
            }
        });
    };
    view! {
        <Form title=tr!("front.vault.giveAccess") save=tr!("vault.grants.grant") open=open busy=busy on_save=save>
            <div class="po-form-pair">
                <Select label=tr!("vault.secrets.nameLabel") choices=secrets value=which titled=true />
                <Select label=tr!("front.vault.toWhom") choices=readers value=to titled=true />
            </div>
            <div class="po-form-pair">
                {whom}
                <Select label=tr!("front.engines.readFor") choices=choices(&GIVEN_FOR, |it| it) value=minutes titled=true />
            </div>
            <p class="po-hint" class:po-tone--warning=move || *to.read() == ANYWHERE>{hint}</p>
            <Field label=tr!("front.vault.note") value=note />
            <Entry typed=typed />
            {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
        </Form>
    }
}
