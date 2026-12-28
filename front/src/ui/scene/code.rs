//! The code of a project, that a block only names: the server says what it is made of, and one goes from a folder to those that
//! it holds.

use std::sync::Arc;

use leptos::prelude::*;
use leptos_router::components::A;
use po_contract::code::{CodeMap, CodePart, CodePartKind};
use po_scene::structure::{As, Code as Asked, Given, Link, Structure, Thing};

use super::made::{Acts, Made};
use crate::api::{self, encoded, with_query};
use crate::nav;
use crate::reading::{Answer, reading};
use crate::shell::Here;
use crate::tr;

/// What is left of a path after that of what holds it; `None` when it is not in it.
fn within<'a>(path: &'a str, holder: &str) -> Option<&'a str> {
    if holder.is_empty() {
        return Some(path);
    }
    path.strip_prefix(holder)?.strip_prefix('/')
}

/// The part that is this path, or the nearest one that holds it.
fn nearest(parts: &[CodePart], path: &str) -> Option<usize> {
    let holds = |it: &CodePart| {
        let is_in = it.kind != CodePartKind::File && within(path, &it.path).is_some();
        it.path == path || is_in
    };
    let all = parts.iter().enumerate().filter(|it| holds(it.1));
    // What is in the small ones of a folder is nearer to them than to the folder.
    let near = all.max_by_key(|(_, it)| (it.path.len(), it.kind == CodePartKind::Rest));
    near.map(|it| it.0).filter(|_| !path.is_empty())
}

fn made(map: &CodeMap, asked: &Asked) -> Result<Structure, Vec<String>> {
    let thing = |it: &CodePart| {
        let holder = it.inside.map_or(&*map.folder, |n| &map.parts[n].path);
        let files = (it.kind != CodePartKind::File)
            .then(|| tr!("front.scene.code.files", count = it.files));
        let [to, from] = it.outside;
        // No link can show them here: they would look as if they were not.
        let outside =
            (to + from > 0).then(|| tr!("front.scene.code.outside", to = to, from = from));
        Thing {
            label: match it.kind {
                // The small ones of a folder have no name: they are so many more of it.
                CodePartKind::Rest => {
                    let folder = it.path.rsplit('/').next().unwrap_or_default();
                    format!("{folder} +{}", it.files).trim_start().to_string()
                }
                _ => within(&it.path, holder).unwrap_or(&it.path).to_string(),
            },
            text: files
                .into_iter()
                .chain(outside)
                .collect::<Vec<_>>()
                .join(" · "),
            inside: it.inside,
            size: Some(it.symbols as f64),
            height: it.commits,
            ..Thing::default()
        }
    };
    let link = |it: &[usize; 3]| Link {
        from: it[0],
        to: it[1],
        weight: it[2] as f64,
        is_flow: false,
    };
    let commits = || tr!("front.scene.code.commits");
    let given = |how| Given {
        title: match asked.title.is_empty() {
            true => asked.project.clone(),
            false => asked.title.clone(),
        },
        caption: asked.caption.clone(),
        how: Some(how),
        measures: [
            tr!("front.scene.code.symbols"),
            if map.is_counted {
                commits()
            } else {
                String::new()
            },
            String::new(),
            tr!("front.scene.code.imports"),
        ],
        things: map.parts.iter().map(thing).collect(),
        links: map.links.iter().map(link).collect(),
        chosen: nearest(&map.parts, &asked.chosen),
    };
    // Code whose imports go round has no first one: it is seen as a city, whoever asked for something else.
    let how = asked.how.unwrap_or(As::City);
    given(how).made().or_else(|_| given(As::City).made())
}

/// The folders that one is in, each of which one can go back to.
fn place(project: &str, folder: &str) -> Vec<(String, String)> {
    let mut all = vec![(project.to_string(), String::new())];
    let mut path = String::new();
    for name in folder.split('/').filter(|it| !it.is_empty()) {
        if !path.is_empty() {
            path.push('/');
        }
        path.push_str(name);
        all.push((name.to_string(), path.clone()));
    }
    all
}

#[component]
pub fn Code(asked: Asked) -> impl IntoView {
    let here = use_context::<Here>();
    let folder = RwSignal::new(asked.folder.clone());
    let project = StoredValue::new(asked.project.clone());
    let map = reading(move || {
        let of = format!("/api/projects/{}/code/map", encoded(&project.get_value()));
        let at = with_query(&of, &[("folder", Some(&*folder.read()))]);
        async move { api::get::<CodeMap>(&at).await }
    });
    let parts = StoredValue::new(Vec::<CodePart>::new());
    let shown = RwSignal::new(None::<Arc<Structure>>);
    // The folder that is seen: that which one asked for, once it came.
    let is_in = RwSignal::new(asked.folder.clone());
    let asked = StoredValue::new(asked);
    Effect::new(move |_| {
        let Some(map) = map.ready() else {
            return;
        };
        if map.parts.is_empty() {
            return;
        }
        if let Ok(it) = asked.with_value(|asked| made(&map, asked)) {
            parts.set_value(map.parts);
            is_in.set(map.folder);
            shown.set(Some(Arc::new(it)));
        }
    });
    let acts: Acts = Callback::new(move |n: usize| {
        let Some(it) = parts.with_value(|all| all.get(n).cloned()) else {
            return ().into_any();
        };
        if it.kind == CodePartKind::File {
            let slug = here.map(|it| it.slug.get()).unwrap_or_default();
            let to = nav::of_entity(&slug, "file", &it.path);
            return to
                .map(|to| view! { <p><A href=to attr:class="po-link">{tr!("front.scene.code.see")}</A></p> })
                .into_any();
        }
        let is_here = it.path == *is_in.read();
        let to = it.path;
        (!is_here)
            .then(|| view! { <p><button type="button" class="vw-bouton" on:click=move |_| folder.set(to.clone())>{tr!("front.scene.code.open")}</button></p> })
            .into_any()
    });
    let steps = move || {
        let all = place(&project.get_value(), &is_in.read());
        let last = all.len() - 1;
        all.into_iter().enumerate().map(|(n, (name, path))| match n == last {
            true => view! { <span aria-current="true">{name}</span> }.into_any(),
            false => view! { <button type="button" on:click=move |_| folder.set(path.clone())>{name}</button>" / " }.into_any(),
        }).collect_view()
    };
    let is_coming = Memo::new(move |_| *folder.read() != *is_in.read());
    let comes = move || {
        is_coming.get().then(|| match map.get() {
            Answer::Failed(why) => why.said(),
            _ => tr!("front.scene.code.loading"),
        })
    };
    let place = ViewFn::from(move || {
        view! {
            <nav class="po-made-place" aria-label=tr!("front.scene.code.place") dir="ltr">{steps}</nav>
            <p class="po-made-of po-made-comes" role="status">{comes}</p>
        }
    });
    let is_there = Memo::new(move |_| shown.read().is_some());
    let place = StoredValue::new(place);
    move || {
        let nothing = || tr!("front.scene.code.nothing", project = project.get_value());
        if is_there.get() {
            // Kept while another folder is read: only what is on the stage changes.
            let it = Signal::derive(move || shown.get().unwrap_or_default());
            return view! { <Made it=it acts=acts place=place.get_value() /> }.into_any();
        }
        let says = match map.get() {
            Answer::Failed(why) if why.is_not_found() => {
                let at = folder.get_untracked();
                tr!(
                    "front.scene.code.unknown",
                    folder = format!("{} /{at}", project.get_value())
                )
            }
            Answer::Failed(why) => why.said(),
            Answer::Ready(_) => nothing(),
            Answer::Waiting => tr!("front.scene.code.loading"),
        };
        view! { <p class="po-scene-says" role="status">{says}</p> }.into_any()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(path: &str, inside: Option<usize>, kind: CodePartKind) -> CodePart {
        CodePart {
            path: path.into(),
            inside,
            kind,
            files: 3,
            symbols: 5,
            commits: None,
            outside: [0, 0],
        }
    }

    #[test]
    fn what_is_chosen_is_the_nearest_that_is_seen() {
        use CodePartKind::{File, Folder, Rest};
        let parts = [
            part("src/chat", None, Folder),
            part("src/chatter.rs", None, File),
            part("src/chat/manager.rs", Some(0), File),
            part("src/chat", Some(0), Rest),
        ];
        assert_eq!(nearest(&parts, "src/chat/manager.rs"), Some(2));
        assert_eq!(nearest(&parts, "src/chat/small.rs"), Some(3));
        assert_eq!(nearest(&parts, "src/chatter.rs"), Some(1));
        assert_eq!(nearest(&parts, "src/chats.rs"), None);
        assert_eq!(nearest(&parts, "docs/a.md"), None);
        assert_eq!(nearest(&parts, ""), None);
    }

    #[test]
    fn one_goes_back_to_each_folder() {
        let all = place("po", "src/chat");
        let all: Vec<_> = all.iter().map(|it| (&*it.0, &*it.1)).collect();
        assert_eq!(all, [("po", ""), ("src", "src"), ("chat", "src/chat")]);
    }
}
