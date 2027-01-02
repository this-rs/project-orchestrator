//! What the projects show to each other: one looks for a skill, sees what it brings, and brings it to a project.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::skills::{BringPublished, PublishedSeen, PublishedWhole, SkillBrought};
use uuid::Uuid;

use super::write::{brought, conflicts, first_of, on_conflict, projects, what_it_brings};
use crate::address::settle;
use crate::api::{self, with_query};
use crate::pages::notes::{Tags, with_all};
use crate::reading::{Answer, Known, Paged, Shape, paged, reading};
use crate::shell::Here;
use crate::ui::{
    Action, Choice, Each, Empty, Fact, FilterBar, Form, More, RelativeTime, Row, RowMenu, Rows,
    RowsToCome, Select, Tone, TryAgain, icon, percent, use_notices, words,
};
use crate::{tr, trn};

const AT_ONCE: usize = 50;

impl Known for PublishedSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

/// How much one can trust it, as the server cuts it (`src/skills/trust.rs`).
fn trust(score: f64) -> impl IntoView {
    let (tone, drawing, word) = match score {
        0.8.. => (Tone::Success, lu::LuShieldCheck, tr!("siteRest.trust.high")),
        0.5.. => (Tone::Neutral, lu::LuShield, tr!("siteRest.trust.medium")),
        0.3.. => (Tone::Warning, lu::LuShieldAlert, tr!("siteRest.trust.low")),
        _ => (Tone::Danger, lu::LuShieldX, tr!("siteRest.trust.untrusted")),
    };
    view! { <span class=format!("po-status {}", tone.class())>{icon(drawing)}{word}" "{percent(score)}</span> }
}

/// Where it comes from.
fn from(skill: &PublishedSeen) -> impl IntoView + use<> {
    let name = skill.source_project_name.clone();
    view! {
        <Fact says=tr!("siteSkills.common.from", source = name) />
        {skill.is_remote.then(|| view! { <Fact drawing=lu::LuGlobe says=tr!("siteSkills.common.remote") /> })}
    }
}

#[component]
pub fn Catalogue() -> impl IntoView {
    let text = || RwSignal::new(String::new());
    let (typed, looked_for, least) = (text(), text(), text());
    settle(typed, looked_for);
    let published: Paged<PublishedSeen> = paged(AT_ONCE, move || {
        let (words, least) = (looked_for.get(), least.get());
        move |offset: usize, limit: usize| {
            let (offset, limit) = (offset.to_string(), limit.to_string());
            let told = |it: &str| Some(it.trim().to_string()).filter(|it| !it.is_empty());
            let (words, least) = (told(&words), told(&least));
            let query = [
                ("query", words.as_deref()),
                ("min_trust", least.as_deref()),
                ("offset", Some(&*offset)),
                ("limit", Some(&*limit)),
            ];
            let at = with_query("/api/registry/search", &query);
            async move { api::get(&at).await }
        }
    });
    let levels = with_all(
        tr!("siteSkills.skillBrowser.trust.any"),
        [
            Choice::new("0.8", tr!("siteSkills.skillBrowser.trust.high")),
            Choice::new("0.5", tr!("siteSkills.skillBrowser.trust.medium")),
            Choice::new("0.3", tr!("siteSkills.skillBrowser.trust.low")),
        ],
    );
    let levels = StoredValue::new(levels);
    let on = Signal::derive(move || {
        let least = least.read();
        let levels = levels.get_value().into_iter();
        let kept = levels.filter(|it| !it.value.is_empty() && it.value == *least);
        kept.map(|it| it.label).collect::<Vec<_>>()
    });
    let clear = Callback::new(move |()| least.set(String::new()));
    let brings = RwSignal::new(None::<PublishedSeen>);
    let row = move |it: PublishedSeen| {
        let whole = it.clone();
        let bring = Action::new(tr!("siteSkills.common.import"), lu::LuDownload, move || {
            brings.set(Some(whole.clone()))
        });
        let (menu_of, ms) = (it.name.clone(), it.published_at.timestamp_millis());
        let imports = usize::try_from(it.import_count).unwrap_or_default();
        let come_from = from(&it);
        view! {
            <Row title=it.name says=it.description
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
                facts=ViewFnOnce::from(move || view! {
                    {trust(it.trust_score)}
                    {come_from}
                    <Fact says=trn!("siteSkills.nouns.note.one", "siteSkills.nouns.note.other", it.note_count) />
                    {(it.protocol_count > 0).then(|| view! {
                        <Fact says=trn!("siteSkills.nouns.protocol.one", "siteSkills.nouns.protocol.other", it.protocol_count) />
                    })}
                    {(imports > 0).then(|| view! {
                        <Fact says=trn!("siteSkills.nouns.import.one", "siteSkills.nouns.import.other", imports) />
                    })}
                    <Tags tags=it.tags />
                })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![bring] /> }) />
        }
    };
    let items = Signal::derive(move || match published.state.get() {
        Answer::Ready(pages) => pages.items,
        _ => Vec::new(),
    });
    let shape = Memo::new(move |_| {
        let state = published.state;
        state.with(|answer| Shape::of(answer, |pages| pages.items.is_empty()))
    });
    let total = move || published.total().unwrap_or_default();
    let list = move || {
        match shape.get() {
        Shape::Waiting => view! { <RowsToCome rows=4 /> }.into_any(),
        Shape::Failed(why) => {
            let again = Callback::new(move |()| published.again());
            view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
        }
        Shape::Nothing if looked_for.read().trim().is_empty() && least.read().is_empty() => view! {
            <Empty title=tr!("siteSkills.skillBrowser.noPublished") says=tr!("siteSkills.skillBrowser.noPublishedHint") />
        }
        .into_any(),
        Shape::Nothing => view! {
            <Empty title=tr!("siteSkills.skillBrowser.noMatching") says=tr!("siteSkills.skillBrowser.tryDifferent")
                action=ViewFnOnce::from(move || view! {
                    <button type="button" class="vw-bouton" on:click=move |_| { clear.run(()); typed.set(String::new()); }>
                        {tr!("siteSkills.common.clear")}
                    </button>
                }) />
        }
        .into_any(),
        Shape::Something => view! {
            <div class="po-list-head"><span>
                {move || trn!("siteSkills.nouns.publishedSkill.one", "siteSkills.nouns.publishedSkill.other", total())}
            </span></div>
            <Rows label=tr!("siteSkills.skillBrowser.listLabel")><Each of=items row=row /></Rows>
            <Show when=move || items.read().len() < total()><More list=published /></Show>
        }
        .into_any(),
    }
    };
    view! {
        <FilterBar words=typed hint=tr!("siteSkills.skillBrowser.searchPlaceholder") on=on on_clear=clear>
            <Select label=tr!("siteSkills.skillBrowser.trust.any") choices=levels.get_value() value=least />
        </FilterBar>
        {list}
        {move || brings.get().map(|skill| {
            let open = RwSignal::new(true);
            Effect::new(move |_| if !open.get() { brings.set(None) });
            view! { <Bring skill=skill open=open on_done=Callback::new(move |()| published.again()) /> }
        })}
    }
}

/// What it brings, where to, and what is done when the project has one of this name.
#[component]
fn Bring(skill: PublishedSeen, open: RwSignal<bool>, on_done: Callback<()>) -> impl IntoView {
    /// How many of its notes are shown.
    const SHOWN: usize = 5;
    let (here, notices) = (Here::using(), use_notices());
    let id = skill.id;
    let project = first_of(here, String::new());
    let conflict = RwSignal::new("skip".to_string());
    let (wrong, busy) = (RwSignal::new(None::<String>), RwSignal::new(false));
    // One of another server is not kept here: only what its row says is known.
    let whole =
        reading(
            move || async move { api::get::<PublishedWhole>(&format!("/api/registry/{id}")).await },
        );
    let save = move || {
        let Ok(project_id) = project.read_untracked().parse() else {
            return wrong.set(Some(tr!("forms.error.project")));
        };
        let with = BringPublished {
            project_id,
            conflict_strategy: on_conflict(&conflict.read_untracked()),
        };
        busy.set(true);
        leptos::task::spawn_local(async move {
            let at = format!("/api/registry/{id}/import");
            match api::write::<SkillBrought>(Method::POST, &at, &with).await {
                Ok(it) => {
                    notices.done(brought(&it));
                    on_done.try_run(());
                    open.try_set(false);
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    let brings = move || match whole.get() {
        Answer::Waiting => {
            view! { <p class="po-low">{tr!("siteSkills.importWizard.loadingDetails")}</p> }
                .into_any()
        }
        Answer::Failed(_) => ().into_any(),
        Answer::Ready(PublishedWhole { package }) => {
            let left = package.notes.len().saturating_sub(SHOWN);
            let facts = what_it_brings(&package);
            let notes = package.notes.into_iter().take(SHOWN).map(|note| {
                view! { <li><span class="po-low">{words::spelled(&note.note_type)}" · "</span><bdi>{words::gist(&note.content)}</bdi></li> }
            });
            view! {
                <div class="po-row-facts">{facts}</div>
                <ul class="po-brings">
                    {notes.collect_view()}
                    {(left > 0).then(|| view! { <li class="po-low">{tr!("siteSkills.common.more", count = left)}</li> })}
                </ul>
            }
            .into_any()
        }
    };
    let choices = conflicts(
        tr!("siteSkills.importWizard.strategy.skip"),
        tr!("siteSkills.importWizard.strategy.merge"),
        tr!("siteSkills.importWizard.strategy.replace"),
    );
    let come_from = from(&skill);
    view! {
        <Form title=tr!("siteSkills.importWizard.title") save=tr!("siteSkills.importWizard.importAction") open=open busy=busy on_save=save>
            <section class="po-card" aria-label=tr!("siteSkills.importWizard.packageContents")>
                <p><bdi>{skill.name}</bdi></p>
                {(!skill.description.is_empty()).then(|| view! { <p class="po-row-says"><bdi>{skill.description}</bdi></p> })}
                <div class="po-row-facts">{trust(skill.trust_score)}{come_from}</div>
                <p class="po-low">{tr!("siteRest.trust.hint")}</p>
                {brings}
            </section>
            <Select label=tr!("siteSkills.importWizard.destination") choices=projects(here) value=project titled=true />
            <Select label=tr!("siteSkills.importWizard.ifExists") choices=choices value=conflict titled=true />
            {move || wrong.get().map(|says| view! { <p class="vw-champ-erreur" role="alert">{says}</p> })}
        </Form>
    }
}
