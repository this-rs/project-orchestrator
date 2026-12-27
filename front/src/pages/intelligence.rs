//! Only a workspace member may become the project of a view. Reload one
//! complete answer after an interruption: no layer depends on a stale cursor.
use super::{
    one::named_here,
    operations::{rows, show},
    project::KnownSoFar,
    projects,
};
use crate::ui::{Choice, Empty, Page, Row, Rows, Search, Section, Select};
use crate::{
    address::keep,
    api, live,
    nav::{self, Concept},
    reading::reading,
    shell::Here,
    tr,
};
use leptos::prelude::*;
use po_contract::{
    events::EntityType,
    intelligence::{Drawing, Edge, Node, Projection},
};
use std::collections::{HashMap, HashSet};

const LAYERS: [&str; 8] = [
    "code",
    "fabric",
    "knowledge",
    "neural",
    "skills",
    "behavioral",
    "pm",
    "chat",
];
const PAGE: usize = 50;

#[derive(Clone, Copy, PartialEq)]
enum Tab {
    Summary,
    Graph,
    Vectors,
}

fn explorer(tab: Tab) -> impl IntoView {
    let here = Here::using();
    let wanted = named_here();
    show(here.projects, move |all| {
        let Some(p) = all.into_iter().find(|it| it.slug == wanted.get()) else {
            return view! { <Empty title=tr!("front.catalog.unavailable") /> }.into_any();
        };
        let slug = StoredValue::new(p.slug.clone());
        let project = projects::page_of(&here.slug.read(), &p.slug);
        let base = format!("{project}/intelligence");
        let graph = format!("{base}/graph");
        let maps = format!("{base}/vector-space");
        let below = match tab {
            Tab::Summary => view! {<KnownSoFar slug=slug />}.into_any(),
            Tab::Graph => drawing(&p.slug).into_any(),
            Tab::Vectors => projection(&p.slug).into_any(),
        };
        view! {
            <Page title=p.name>
                <nav class="po-thing-does" aria-label=tr!("front.projects.layers")>
                    <a class="vw-bouton" href=project>{Concept::Projects.name()}</a>
                    <a class="vw-bouton" href=base>{tr!("projects.common.health")}</a>
                    <a class="vw-bouton" href=graph>{tr!("planDetail.tabs.graph")}</a>
                    <a class="vw-bouton" href=maps>{tr!("front.explore.space")}</a>
                </nav>
                {below}
            </Page>
        }
        .into_any()
    })
}

#[component]
pub fn Intelligence() -> impl IntoView {
    explorer(Tab::Summary)
}
#[component]
pub fn Graph() -> impl IntoView {
    explorer(Tab::Graph)
}
#[component]
pub fn Vectors() -> impl IntoView {
    explorer(Tab::Vectors)
}

fn drawing(slug: &str) -> impl IntoView + use<> {
    let live = live::using();
    let at = format!(
        "{}/graph?layers={}&limit=20000",
        projects::at(slug),
        LAYERS.join(",")
    );
    let data = reading(move || {
        use EntityType::*;
        for kind in [
            Project,
            FeatureGraph,
            Skill,
            Protocol,
            Note,
            Decision,
            Constraint,
            Plan,
            Task,
            Step,
            Milestone,
            Release,
            Commit,
            ChatSession,
            Learning,
        ] {
            live.follow(kind);
        }
        let at = at.clone();
        async move {
            let graph = api::get::<Drawing>(&at).await?;
            if !closed(&graph) {
                return Err(api::Failure::Inconsistent);
            }
            Ok(graph)
        }
    });
    let args = leptos_router::hooks::use_query_map().get_untracked();
    let q = RwSignal::new(args.get("q").unwrap_or_default());
    let layer = RwSignal::new(
        args.get("layer")
            .filter(|v| LAYERS.contains(&v.as_str()))
            .unwrap_or_default(),
    );
    let selected = RwSignal::new(args.get("node").unwrap_or_default());
    keep([("q", q), ("layer", layer), ("node", selected)]);
    let mut choices = vec![Choice::new("", tr!("front.explore.all"))];
    choices.extend(LAYERS.map(|v| Choice::new(v, v)));
    let body = show(data, move |g| {
        let graph = StoredValue::new(g);
        let shown = RwSignal::new(PAGE);
        Effect::new(move |_| {
            q.track();
            layer.track();
            shown.set(PAGE);
        });
        let list = move || {
            graph.with_value(|g|{
            let terms=q.read().to_lowercase();
            let filter=layer.read();
            let mut matching=g.nodes.iter().filter(|n|{
                (filter.is_empty() || n.layer==*filter) &&
                (terms.is_empty() || n.label.to_lowercase().contains(&terms) || n.id.to_lowercase().contains(&terms))
            });
            let slice=matching.by_ref().take(shown.get()).cloned().collect::<Vec<_>>();
            let more=matching.next().is_some();
            let items=rows(slice,move |n|select_node(n,selected));
            view!{
                <div data-graph-nodes="">{items}</div>
                {more.then(||view!{<button class="vw-bouton" on:click=move |_|shown.update(|n|*n+=PAGE)>{tr!("ui.loadMore.more")}</button>})}
            }
        })
        };
        let focused = move || graph.with_value(|g| focus(g, selected));
        let (nodes, edges) = graph.with_value(|g| (g.nodes.len(), g.edges.len()));
        view!{ <div data-nodes=nodes data-edges=edges>
            {focused}
            <Section title=tr!("front.explore.nodes") count=Signal::stored(Some(nodes))>{list}</Section>
        </div> }.into_any()
    });
    view! {
        <Select label=tr!("front.projects.layers") choices=choices value=layer />
        <Search words=q hint=tr!("front.catalog.search") />
        {body}
    }
}

fn closed(g: &Drawing) -> bool {
    let ids = g.nodes.iter().map(|n| &n.id).collect::<HashSet<_>>();
    ids.len() == g.nodes.len()
        && g.edges
            .iter()
            .all(|edge| ids.contains(&edge.source) && ids.contains(&edge.target))
}

fn select_node(n: Node, selected: RwSignal<String>) -> impl IntoView {
    let label = if n.label.is_empty() {
        n.id.clone()
    } else {
        n.label
    };
    let key = n.id.clone();
    view! { <li class="po-row" data-entity=key>
        <div class="po-row-body">
            <button type="button" class="vw-bouton" on:click=move |_|selected.set(n.id.clone())>{label}</button>
            <p class="po-row-says">{n.layer}" · "{n.kind}</p>
        </div>
    </li> }
}

fn other<'a>(edge: &'a Edge, id: &str) -> Option<(&'a str, &'static str)> {
    if edge.source == id {
        Some((&edge.target, "→"))
    } else if edge.target == id {
        Some((&edge.source, "←"))
    } else {
        None
    }
}

fn focus(g: &Drawing, selected: RwSignal<String>) -> AnyView {
    let here = Here::using();
    let id = selected.read();
    let Some(n) = g
        .nodes
        .iter()
        .find(|n| n.id == *id)
        .or_else(|| g.nodes.first())
    else {
        return ().into_any();
    };
    let names: HashMap<_, _> = g.nodes.iter().map(|n| (&*n.id, n.label.as_str())).collect();
    let edges: Vec<_> = g
        .edges
        .iter()
        .filter_map(|edge| {
            let (key, arrow) = other(edge, &n.id)?;
            let name = names
                .get(key)
                .filter(|s| !s.is_empty())
                .copied()
                .unwrap_or(key);
            Some((key.to_owned(), name.to_owned(), arrow, edge.clone()))
        })
        .collect();
    let count = edges.len();
    let title = n.label.clone();
    let focus_id = n.id.clone();
    let kind = n.kind.clone();
    let at = nav::of_entity(&here.slug.read(), &n.kind, &n.id);
    let links = rows(edges, move |(key, name, arrow, e)| {
        view! {
            <li class="po-row" data-from=e.source data-to=e.target data-relation=e.kind.clone()>
                <div class="po-row-body">
                    <span>{e.kind.clone()}" "{arrow}" "</span>
                    <button class="vw-bouton" type="button" on:click=move |_|selected.set(key.clone())>{name}</button>
                </div>
            </li>
        }
    });
    view!{
        <div data-focus=focus_id>
            <Rows><Row title=title href=at says=kind /></Rows>
            <Section title=tr!("front.explore.links") count=Signal::stored(Some(count))>{links}</Section>
        </div>
    }.into_any()
}

fn projection(slug: &str) -> impl IntoView + use<> {
    let live = live::using();
    let at = format!("{}/embeddings/projection?dimensions=2", projects::at(slug));
    let data = reading(move || {
        live.follow(EntityType::Note);
        live.follow(EntityType::Skill);
        live.follow(EntityType::Learning);
        let at = at.clone();
        async move { api::get::<Projection>(&at).await }
    });
    let here = Here::using();
    show(data, move |cloud| {
        if cloud.points.is_empty() {
            return view! { <Empty title=tr!("front.catalog.empty") /> }.into_any();
        }
        let bounds = |values: Vec<f64>| {
            values
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &v| {
                    (low.min(v), high.max(v))
                })
        };
        let xb = bounds(cloud.points.iter().map(|p| p.x).collect());
        let yb = bounds(cloud.points.iter().map(|p| p.y).collect());
        // Equal scale on both axes preserves distances and makes singleton
        // or coincident points a finite, centred plot.
        let scale = 630.0 / (xb.1 - xb.0).max(yb.1 - yb.0).max(f64::EPSILON);
        let coords: HashMap<_, _> = cloud
            .points
            .iter()
            .map(|p| {
                let x = 350.0 + (p.x - (xb.0 + xb.1) * 0.5) * scale;
                let y = 350.0 - (p.y - (yb.0 + yb.1) * 0.5) * scale;
                (p.id, (x, y))
            })
            .collect();
        let lines = cloud
            .synapses
            .iter()
            .filter_map(|s| {
                let &(x1, y1) = coords.get(&s.source)?;
                let &(x2, y2) = coords.get(&s.target)?;
                let opacity = 0.07 + 0.38 * s.weight.clamp(0.0, 1.0);
                Some(view! {<line x1=x1 y1=y1 x2=x2 y2=y2 stroke="currentColor" opacity=opacity />})
            })
            .collect_view();
        let picked = RwSignal::new(cloud.points[0].id);
        let dots=cloud.points.iter().map(|p|{
            let id=p.id;
            let (x,y)=coords[&id];
            let label=p.content_preview.clone();
            view!{<circle data-point=id.to_string() cx=x cy=y r=move ||if picked.get()==id{9}else{5}
                fill=move ||if picked.get()==id{"#e6a14c"}else{"#3886c5"}
                style="cursor:pointer" on:click=move |_|picked.set(id)>
                <title>{label}</title>
            </circle>}
        }).collect_view();
        let n = cloud.points.len();
        let method = format!(
            "{} · {}D → 2D · {} / {}",
            cloud.method, cloud.dimensions, n, cloud.point_limit
        );
        let choices = cloud
            .points
            .iter()
            .map(|p| Choice::new(p.id.to_string(), &p.content_preview))
            .collect::<Vec<_>>();
        let choice = RwSignal::new(picked.get_untracked().to_string());
        Effect::new(move |_| choice.set(picked.get().to_string()));
        Effect::new(move |_| {
            if let Ok(id) = choice.read().parse()
                && id != picked.get_untracked()
            {
                picked.set(id);
            }
        });
        let points = StoredValue::new(cloud.points);
        let chosen = move || {
            points.with_value(|items| {
                let id = picked.get();
                let it = items.iter().find(|p| p.id == id)?;
                let href = here.one(Concept::Notes, id);
                let name = it.content_preview.clone();
                let says = it.importance.clone();
                Some(view! {<Rows><Row title=name href=href says=says /></Rows>})
            })
        };
        view! {
            <Section title=method>
                <Select label=Concept::Notes.name() choices=choices value=choice />
                {chosen}
                <svg viewBox="0 0 700 700" role="img" aria-label=tr!("front.explore.space")
                    style="display:block;width:100%;max-height:62vh">
                    {lines}{dots}
                </svg>
            </Section>
        }
        .into_any()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lost_endpoint_invalidates_the_whole_drawing() {
        let mut g:Drawing=serde_json::from_str(r#"{"nodes":[{"id":"n","type":"note","layer":"knowledge","label":"A"},{"id":"t","type":"task","layer":"pm","label":"B"}],"edges":[{"source":"n","target":"t","layer":"knowledge","type":"LINK"}]}"#).unwrap();
        assert!(closed(&g));
        assert_eq!(other(&g.edges[0], "t"), Some(("n", "←")));
        assert_eq!(other(&g.edges[0], "n"), Some(("t", "→")));
        assert_eq!(other(&g.edges[0], "no"), None);
        g.nodes.pop();
        assert!(!closed(&g));
        g.edges.clear();
        assert!(closed(&g));
        g.nodes.push(g.nodes[0].clone());
        assert!(!closed(&g));
    }
}
