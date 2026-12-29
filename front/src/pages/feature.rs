//! One feature: its code as something that one goes round, what each part does there, and what it shares with others.

use std::sync::Arc;

use icondata_lu as lu;
use leptos::html;
use leptos::prelude::*;
use leptos_router::hooks::use_query_map;
use po_contract::events::EntityType;
use po_contract::features::{
    EntitySeen, FeatureGraphWhole, FeatureMeasured, FeatureNear, FeaturesNear,
};
use uuid::Uuid;

use super::features::said::{
    By, Group, Kind, Role, groups, holds, key, matters, place, sentence, title,
};
use super::features::{Include, Scene, Seen, Words, as_written, at, called, goes, scene};
use super::one::{One, Without, named_here};
use super::parts::{AddButton, takes_away};
use super::projects::page_of;
use super::relations::Several;
use crate::api::{self, encoded};
use crate::live;
use crate::nav::{self, Concept};
use crate::reading::{Known, Reading, reading};
use crate::shell::Here;
use crate::ui::{
    Action, Empty, Fact, Gauge, Gauges, HowItWorks, Made, RelativeTime, Row, RowMenu, Search,
    Section, Tone, copied, icon, percent, use_notices, words,
};
use crate::{tr, trn};

impl Known for FeatureGraphWhole {
    fn id(&self) -> Uuid {
        self.graph.heading.id
    }
}

type It = Memo<Option<FeatureGraphWhole>>;

#[component]
pub fn FeatureGraph() -> impl IntoView {
    let (live, id) = (live::using(), named_here());
    let feature = reading(move || {
        live.follow(EntityType::FeatureGraph);
        let id = id.get();
        async move {
            api::get::<FeatureGraphWhole>(&format!("/api/feature-graphs/{}", encoded(&id))).await
        }
    });
    let without = Without {
        not_there: tr!("front.features.notFound"),
        back: Concept::FeatureGraphs.name(),
        failed: tr!("featureGraphs.detail.loadFailed"),
    };
    let title = |it: &FeatureGraphWhole| called(&it.graph);
    let page = move |id, it| view! { <Whole id=id it=it feature=feature /> };
    view! { <One of=feature among=Concept::FeatureGraphs title=title without=without page=page /> }
}

/// Where the code of its project is: nobody needs to read it before each file.
fn root_of(here: Here, it: It) -> Memo<String> {
    let root = move || {
        let owner = it.read().as_ref()?.graph.heading.project_id?;
        let known = here.projects.ready()?;
        known.into_iter().find(|it| it.id == owner)?.root_path
    };
    Memo::new(move |_| root().unwrap_or_default())
}

#[component]
fn Whole(id: Uuid, it: It, feature: Reading<FeatureGraphWhole>) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let name = Signal::derive(move || {
        let it = it.read();
        it.as_ref().map(|it| called(&it.graph)).unwrap_or_default()
    });
    let adds = RwSignal::new(false);
    let to_the_list = move || here.goes_back(&id.to_string(), Concept::FeatureGraphs);
    let copy = move || copied(notices, id.to_string(), tr!("siteKnowledge.note.copied"));
    let actions = move || {
        let written = it.read().as_ref().map(|it| it.graph.heading.name.clone());
        let all = vec![
            Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuCopy, copy),
            goes(notices, id, written.unwrap_or_default(), to_the_list),
        ];
        view! { <RowMenu of=name actions=all /> }
    };
    let owner = move || {
        let owner = it.read().as_ref()?.graph.heading.project_id?;
        let known = here.projects.ready()?;
        let project = known.into_iter().find(|it| it.id == owner)?;
        let page = page_of(&here.slug.read(), &project.slug);
        Some(
            view! { <a class="po-fact" href=page>{icon(Concept::Projects.icon())}<bdi>{project.name}</bdi></a> },
        )
    };
    let facts = move || {
        let it = it.get()?;
        let graph = it.graph;
        let written = as_written(&graph);
        let function = graph.entry_function.filter(|it| !it.is_empty());
        let (many, linked) = (it.entities.len(), it.relations.len());
        let made = graph.heading.created_at.timestamp_millis();
        let before = format!("{} ", tr!("featureGraphs.detail.created"));
        Some(view! {
            {written.map(|name| view! { <code class="po-low">{name}</code> })}
            {function.map(|name| view! {
                <span class="po-fact">{icon(lu::LuPlay)}{tr!("featureGraphs.detail.builtFrom")}" "<code>{name}</code></span>
            })}
            {graph.build_depth.filter(|n| *n > 0).map(|n| view! {
                <Fact drawing=lu::LuLayers title=tr!("featureGraphs.list.buildDepth") says=tr!("featureGraphs.list.depth", n = n) />
            })}
            <Fact drawing=lu::LuBoxes says=trn!("featureGraphs.counts.entity.one", "featureGraphs.counts.entity.other", many) />
            {(linked > 0).then(|| view! {
                <Fact drawing=lu::LuSpline says=trn!("featureGraphs.counts.relation.one", "featureGraphs.counts.relation.other", linked) />
            })}
            <RelativeTime ms=made before=before />
        })
    };
    let says = move || {
        let it = it.read();
        let says = it.as_ref()?.graph.heading.description.clone();
        let says = says.filter(|it| !it.trim().is_empty())?;
        Some(view! { <p class="po-thing-says"><bdi>{says}</bdi></p> })
    };
    let list = move || Concept::FeatureGraphs.at(&here.slug.read());
    let query = use_query_map();
    // The entity that the address names, by its place.
    let chosen = Memo::new(move |_| {
        let asked = query.read().get("entity")?;
        let it = it.read();
        let mut all = it.as_ref()?.entities.iter();
        all.position(|it| key(it) == asked)
    });
    let is_empty = Memo::new(move |_| it.read().as_ref().is_none_or(|it| it.entities.is_empty()));
    let done = Callback::new(move |()| feature.again());
    let add = move || {
        view! { <AddButton says=tr!("featureGraphs.detail.addEntity") on_press=move || adds.set(true) /> }
    };
    let page = here.one(Concept::FeatureGraphs, id);
    view! {
        <article class="po-page">
            <header class="po-thing">
                <a class="po-parent" href=list>{icon(Concept::FeatureGraphs.icon())}{Concept::FeatureGraphs.name()}</a>
                <div>
                    <h1><bdi>{name}</bdi></h1>
                    <div class="po-thing-does">{add()}{actions}</div>
                </div>
                {says}
                <div class="po-row-facts">{owner}{facts}</div>
            </header>
            <HowItWorks says=tr!("front.features.explainer") />
            <Show when=move || !is_empty.get() fallback=move || view! {
                <Empty title=tr!("featureGraphs.detail.noEntities") says=tr!("featureGraphs.detail.noEntitiesDescription")
                    action=ViewFnOnce::from(move || view! {
                        <button type="button" class="vw-bouton" on:click=move |_| adds.set(true)>{tr!("featureGraphs.detail.addEntity")}</button>
                    }) />
            }>
                <Around it=it chosen=chosen />
                <Vitals id=id />
                <Entities id=id it=it chosen=chosen page=page again=done />
            </Show>
            <Near id=id />
        </article>
        <Show when=move || adds.get()>
            <Include id=id open=adds on_done=done />
        </Show>
    }
}

/// The feature on a stage: where it is written, or what goes to what.
#[component]
fn Around(it: It, chosen: Memo<Option<usize>>) -> impl IntoView {
    let here = Here::using();
    let root = root_of(here, it);
    let seen = RwSignal::new(Seen::Written);
    let made = Memo::new(move |_| {
        let it = it.read();
        let words = Words {
            importance: tr!("featureGraphs.browser.importance"),
            links: tr!("front.features.links"),
            root: root.get(),
        };
        let mut made = scene(it.as_ref()?, seen.get(), &words)?;
        let first = chosen.get_untracked().and_then(|entity| made.place(entity));
        made.structure.chosen = first;
        Some(made)
    });
    let structure = Memo::new(move |_| {
        let made = made.read();
        Arc::new(
            made.as_ref()
                .map(|it| it.structure.clone())
                .unwrap_or_default(),
        )
    });
    let only = RwSignal::new(None);
    let stage = NodeRef::<html::Div>::new();
    // Chosen in the list, further down: it is shown on the stage, and one is brought there.
    Effect::new(move |before: Option<Option<usize>>| {
        let entity = chosen.get();
        if before.is_some_and(|before| before != entity)
            && let Some(entity) = entity
        {
            let made = made.read_untracked();
            only.set(made.as_ref().and_then(|it| it.place(entity)));
            if let Some(stage) = stage.get_untracked() {
                stage.scroll_into_view();
            }
        }
        entity
    });
    let entity_at = move |n: usize| {
        let made = made.read_untracked();
        let entity = made.as_ref()?.entities.get(n).copied().flatten()?;
        it.read_untracked().as_ref()?.entities.get(entity).cloned()
    };
    let acts = Callback::new(move |n: usize| match entity_at(n) {
        Some(entity) => known_of(here, &entity, &root.read_untracked()).into_any(),
        None => ().into_any(),
    });
    let way = move |value: Seen, says: String| {
        let is_it = move || seen.get() == value;
        view! {
            <button type="button" aria-pressed=move || is_it().to_string() on:click=move |_| seen.set(value)>{says}</button>
        }
    };
    let roles = move || {
        let it = it.read();
        let entities = it
            .as_ref()
            .map(|it| it.entities.as_slice())
            .unwrap_or_default();
        let is_there = |role: &Role| {
            let mut all = entities.iter();
            all.any(|it| Role::of(it.role.as_deref()) == *role)
        };
        let one = |role: Role| {
            let color = format!("background: {}", role.color());
            view! { <li title=role.means()><i style=color aria-hidden="true"></i>{role.many()}</li> }
        };
        Role::ALL
            .into_iter()
            .filter(is_there)
            .map(one)
            .collect_view()
    };
    let left_out = move || {
        let left_out = made.read().as_ref().map_or(0, |it: &Scene| it.left_out);
        (left_out > 0).then(|| {
            let says = trn!(
                "front.features.leftOut.one",
                "front.features.leftOut.other",
                left_out
            );
            view! { <p class="po-hint">{says}</p> }
        })
    };
    let there = Memo::new(move |_| made.read().is_some());
    view! {
        <Section title=tr!("front.features.around") says=tr!("front.features.aroundHint")>
            <div node_ref=stage class="po-tour">
                <div class="po-views" role="group" aria-label=tr!("front.features.seenBy")>
                    {way(Seen::Written, tr!("front.features.written"))}
                    {way(Seen::Linked, tr!("front.features.linked"))}
                </div>
                <Show when=move || there.get()><Made it=structure acts=acts only=only /></Show>
                <ul class="po-roles">{roles}</ul>
                {left_out}
            </div>
        </Section>
    }
}

/// What is known of the entity that one touches.
fn known_of(here: Here, it: &EntitySeen, root: &str) -> impl IntoView + use<> {
    let written = super::features::said::file(it);
    let written = written.zip(place(it, root));
    let to = written.and_then(|(file, says)| {
        let to = nav::of_entity(&here.slug.get_untracked(), "file", file)?;
        Some(view! { <a class="po-link" href=to><code>{says}</code></a> })
    });
    let signature = it.signature.clone().filter(|it| !it.is_empty());
    view! {
        {signature.map(|says| view! { <pre class="po-signature" dir="ltr" tabindex="0"><code>{says}</code></pre> })}
        <p class="po-row-facts">
            <Fact drawing=Kind::of(&it.entity_type).icon() says=Kind::of(&it.entity_type).word() />
            <Fact says=Role::of(it.role.as_deref()).word() />
            {to}
        </p>
    }
}

/// How much it stands alone.
#[component]
fn Vitals(id: Uuid) -> impl IntoView {
    let live = live::using();
    let measured = reading(move || {
        live.follow(EntityType::FeatureGraph);
        async move { api::get::<FeatureMeasured>(&format!("{}/statistics", at(id))).await }
    });
    let gauges = move || {
        let it = measured.ready()?;
        Some(view! { <Gauges all=vitals(&it) /> })
    };
    view! { <Section title=tr!("front.features.vitals")>{gauges}</Section> }
}

/// The part of its relations that stays inside. None: it has none.
fn alone(it: &FeatureMeasured) -> Option<f64> {
    let any = it.internal_edge_count + it.external_edge_count > 0;
    any.then_some((1.0 - it.coupling).clamp(0.0, 1.0))
}

fn vitals(it: &FeatureMeasured) -> Vec<Gauge> {
    let plain = |name: String, says: String, means: String| Gauge {
        name,
        says: says.into_any(),
        level: None,
        means,
    };
    let alone = alone(it).map(|share| {
        let tone = match share {
            0.66.. => Tone::Success,
            0.33.. => Tone::Neutral,
            _ => Tone::Warning,
        };
        (share, tone)
    });
    vec![
        Gauge {
            name: tr!("front.features.alone"),
            says: match alone {
                Some((share, _)) => percent(share).into_any(),
                None => "–".into_any(),
            },
            level: alone,
            means: tr!("front.features.aloneMeans"),
        },
        plain(
            tr!("front.features.inside"),
            it.internal_edge_count.to_string(),
            tr!("front.features.insideMeans"),
        ),
        plain(
            tr!("front.features.outside"),
            it.external_edge_count.to_string(),
            tr!("front.features.outsideMeans"),
        ),
    ]
}

/// All that it includes, by what it does there, by file or by kind.
#[component]
fn Entities(
    id: Uuid,
    it: It,
    chosen: Memo<Option<usize>>,
    page: Signal<String>,
    again: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let root = root_of(here, it);
    let (typed, by) = (RwSignal::new(String::new()), RwSignal::new(By::Role));
    let entities = Memo::new(move |_| {
        let it = it.read();
        it.as_ref()
            .map(|it| it.entities.clone())
            .unwrap_or_default()
    });
    let shown = Memo::new(move |_| {
        let words = typed.read();
        let kept = entities
            .get()
            .into_iter()
            .filter(|it| holds(it, words.trim()));
        groups(kept.collect(), by.get(), &root.read())
    });
    let is_chosen = Memo::new(move |_| {
        let entities = entities.read();
        chosen.get().and_then(|n| entities.get(n)).map(key)
    });
    let row = move |entity: EntitySeen| {
        let name = title(&entity);
        let its = key(&entity);
        let role = Role::of(entity.role.as_deref());
        let kind = Kind::of(&entity.entity_type);
        let says = sentence(&entity);
        // Without a word of what it is for, how it is called says most of it.
        let signature = entity.signature.clone().filter(|_| says.is_none());
        let written = StoredValue::new(entity.clone());
        let written = move || {
            let says = written.with_value(|it| place(it, &root.read()))?;
            let file =
                written.with_value(|it| super::features::said::file(it).map(String::from))?;
            let to = nav::of_entity(&here.slug.read(), "file", &file);
            Some(
                view! { <a class="po-fact" href=to title=file>{icon(lu::LuFileCode)}<bdi dir="ltr">{says}</bdi></a> },
            )
        };
        let much = entity.importance_score.map(|score| {
            let ((tone, level), title) = (matters(score), tr!("featureGraphs.browser.importance"));
            let title = format!("{title} {}", percent(score));
            view! { <span class="po-fact" title=title><span class=format!("po-level-word {}", tone.class())>{level}</span></span> }
        });
        let as_written = super::features::said::code_name(&entity);
        let as_written = (as_written != name).then_some(as_written);
        let facts = move || {
            view! {
                {as_written.map(|name| view! { <code class="po-low">{name}</code> })}
                <span class="po-fact" title=role.means()>{role.word()}</span>
                {much}
                <Fact says=kind.word() />
                {written}
            }
        };
        let out = {
            let (kind, name) = (kind.wire(), encoded(&entity.entity_id));
            let to = format!("{}/entities/{kind}/{name}", at(id));
            let run =
                move || takes_away(notices, to.clone(), tr!("front.features.takenOut"), again);
            Action::new(tr!("front.features.takeOut"), lu::LuUnlink, run).once_sure(
                tr!("front.features.takeOutTitle", name = title(&entity)),
                tr!("front.features.takeOutBody"),
            )
        };
        let (href, mine) = (encoded(&its), its);
        let href = MaybeProp::derive(move || Some(format!("{}?entity={href}", page.get())));
        let is_it = Signal::derive(move || is_chosen.read().as_ref() == Some(&mine));
        let menu_of = name.clone();
        view! {
            <Row title=name href=href chosen=is_it says=says.or(signature).unwrap_or_default()
                leading=ViewFnOnce::from(move || icon(kind.icon()))
                facts=ViewFnOnce::from(facts)
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![out] /> }) />
        }
    };
    let way = move |value: By| {
        let is_it = move || by.get() == value;
        view! {
            <button type="button" aria-pressed=move || is_it().to_string() on:click=move |_| by.set(value)>{value.word()}</button>
        }
    };
    let list = move || {
        let groups = shown.get();
        if groups.is_empty() {
            return view! {
                <Empty title=tr!("featureGraphs.browser.noMatch") says=tr!("featureGraphs.browser.noMatchDescription") />
            }
            .into_any();
        }
        let one = |Group {
                       title,
                       means,
                       entities,
                   }: Group| {
            let of = Signal::stored(entities);
            view! {
                <div class="po-entities">
                    <Several title=title says=means of=of row=row />
                </div>
            }
        };
        groups.into_iter().map(one).collect_view().into_any()
    };
    let count = Signal::derive(move || Some(entities.read().len()));
    view! {
        <Section title=tr!("featureGraphs.detail.entities") says=tr!("front.features.entitiesHint") count=count>
            <div class="po-filters-line">
                <Search words=typed hint=tr!("featureGraphs.browser.search") />
                <div class="po-views" role="group" aria-label=tr!("featureGraphs.browser.groupBy")>{By::ALL.map(way).collect_view()}</div>
            </div>
            {list}
        </Section>
    }
}

/// The features of the same project that have some of the same code: to change one is to change the other.
#[component]
fn Near(id: Uuid) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let near = reading(move || {
        live.follow(EntityType::FeatureGraph);
        async move { api::get::<FeaturesNear>(&format!("{}/overlapping", at(id))).await }
    });
    let of = Signal::derive(move || {
        let mut all = near.ready().map(|it| it.overlapping).unwrap_or_default();
        all.sort_by(|a, b| b.overlap_ratio.total_cmp(&a.overlap_ratio));
        all
    });
    let row = move |it: FeatureNear| {
        let name = match words::is_code(&it.name) {
            true => words::of_code(&it.name),
            false => it.name.clone(),
        };
        let shared = trn!(
            "front.features.shares.one",
            "front.features.shares.other",
            it.shared_count
        );
        let share = tr!("front.features.shareOf", share = percent(it.overlap_ratio));
        let many = it.entity_count;
        view! {
            <Row title=name href=here.one(Concept::FeatureGraphs, it.id)
                facts=ViewFnOnce::from(move || view! {
                    <Fact drawing=lu::LuCombine says=shared />
                    <Fact says=share />
                    <Fact drawing=lu::LuBoxes says=trn!("featureGraphs.counts.entity.one", "featureGraphs.counts.entity.other", many) />
                }) />
        }
    };
    view! {
        <Show when=move || !of.read().is_empty()>
            <Section title=tr!("front.features.near") says=tr!("front.features.nearHint")>
                <Several title=Concept::FeatureGraphs.name() of=of row=row />
            </Section>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_feature_stands_alone_as_much_as_its_relations_stay_inside() {
        let measured = |inside: usize, outside: usize, coupling: f64| FeatureMeasured {
            entity_count: 3,
            role_breakdown: Default::default(),
            internal_edge_count: inside,
            external_edge_count: outside,
            cohesion: 0.0,
            coupling,
            avg_importance: None,
        };
        assert_eq!(alone(&measured(3, 1, 0.25)), Some(0.75));
        assert_eq!(alone(&measured(0, 0, 0.0)), None, "nothing is linked");
    }
}
