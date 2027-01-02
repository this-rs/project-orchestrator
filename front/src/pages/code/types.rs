//! What a type comes from and what comes from it, whatever the language calls that: a class, an interface, a trait.

use std::collections::BTreeSet;

use futures_util::try_join;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::code::{
    InterfaceImplementors, RelatedType, TraitImplementors, TraitOfType, TraitsOfType, TypeLineage,
};

use super::above::owner;
use super::{Of, file_at, inside, split};
use crate::address::settle;
use crate::api::{self, Asked, with_query};
use crate::pages::operations::show;
use crate::reading::reading;
use crate::shell::Here;
use crate::tr;
use crate::ui::{Empty, Fact, Row, Rows, Search, Section};

/// How far one goes up and down.
const DEPTH: &str = "10";

/// All that is known of a type by its name.
#[derive(Debug, Clone, PartialEq, Default)]
struct Kin {
    parents: Vec<RelatedType>,
    children: Vec<RelatedType>,
    /// What implements it, when it is what others implement.
    implementors: Vec<RelatedType>,
    /// What it implements.
    traits: Vec<TraitOfType>,
}

impl Kin {
    fn is_empty(&self) -> bool {
        let Self {
            parents,
            children,
            implementors,
            traits,
        } = self;
        parents.is_empty() && children.is_empty() && implementors.is_empty() && traits.is_empty()
    }
}

/// Those that two answers name are there once.
fn once(all: Vec<RelatedType>) -> Vec<RelatedType> {
    let mut seen = BTreeSet::new();
    let all = all.into_iter();
    all.filter(|it| seen.insert((it.name.clone(), it.path.clone())))
        .collect()
}

async fn kin(name: String, project: Option<String>) -> Asked<Kin> {
    let at = |what: &str, as_what: &str| {
        let query = [
            (as_what, Some(&*name)),
            ("max_depth", Some(DEPTH)),
            ("project_slug", project.as_deref()),
        ];
        with_query(&format!("/api/code/{what}"), &query)
    };
    let (lineage, of_trait, of_interface, traits) = (
        at("class-hierarchy", "type_name"),
        at("trait-impls", "trait_name"),
        at("interface-implementors", "interface_name"),
        at("type-traits", "type_name"),
    );
    let (lineage, of_trait, of_interface, traits) = try_join!(
        api::get::<TypeLineage>(&lineage),
        api::get::<TraitImplementors>(&of_trait),
        api::get::<InterfaceImplementors>(&of_interface),
        api::get::<TraitsOfType>(&traits),
    )?;
    let of_trait = of_trait.implementors.into_iter().map(|it| RelatedType {
        name: it.type_name,
        path: Some(it.file_path),
        depth: None,
    });
    Ok(Kin {
        parents: once(lineage.parents),
        children: once(lineage.children),
        implementors: once(of_trait.chain(of_interface.implementors).collect()),
        traits: traits.traits,
    })
}

/// What a type of this name is linked to.
#[component]
pub fn Lineage(
    #[prop(into)] name: String,
    /// The project that is looked at. None: all of them.
    of: Option<Of>,
    projects: Vec<Of>,
) -> impl IntoView {
    let here = Here::using();
    let (called, slug) = (name.clone(), of.as_ref().map(|it| it.slug.clone()));
    let read = reading(move || kin(called.clone(), slug.clone()));
    let kept = StoredValue::new((name, of, projects));
    show(read, move |it| {
        let (name, of, projects) = kept.get_value();
        if it.is_empty() {
            return view! {
                <Empty title=tr!("code.heritage.noRelatives", name = name) says=tr!("code.heritage.noResultsDescription") />
            }
            .into_any();
        }
        let one = |it: RelatedType| {
            let path = it.path.filter(|it| !it.is_empty());
            let its = path
                .as_ref()
                .and_then(|path| of.clone().or_else(|| owner(path, &projects)));
            let its = its.unwrap_or_default();
            let place = path.as_ref().map(|it| inside(it, &its.root).to_string());
            let file = place.as_deref().map(|it| split(it).0.to_string());
            let href = path.map(|path| Signal::derive(move || file_at(here, &its.slug, &path)));
            let href = MaybeProp::derive(move || href.map(|it| it.get()));
            let far = it
                .depth
                .filter(|it| *it > 1)
                .map(|n| tr!("code.heritage.depth", n = n));
            view! {
                <Row title=it.name href=href facts=ViewFnOnce::from(move || view! {
                    {file.map(|says| view! { <Fact drawing=lu::LuFile title=place.unwrap_or_default() says=says /> })}
                    {far.map(|says| view! { <Fact says=says /> })}
                }) />
            }
        };
        let part = |title: String, says: String, all: Vec<RelatedType>| {
            let n = all.len();
            (n > 0).then(|| {
                let rows = all.into_iter().map(one).collect_view();
                view! { <Section title=title.clone() says=says count=Signal::stored(Some(n))><Rows label=title>{rows}</Rows></Section> }
            })
        };
        let traits = it.traits.into_iter().map(|it| RelatedType {
            name: it.name,
            path: it.file_path,
            depth: None,
        });
        view! {
            {part(tr!("code.heritage.parents"), tr!("code.heritage.parentsDescription"), it.parents)}
            {part(tr!("front.code.implements"), String::new(), traits.collect())}
            {part(tr!("code.heritage.children"), String::new(), it.children)}
            {part(tr!("code.heritage.implementors"), String::new(), it.implementors)}
        }
        .into_any()
    })
}

#[component]
pub fn Types(of: Option<Of>, projects: Vec<Of>) -> impl IntoView {
    let (typed, name) = (RwSignal::new(String::new()), RwSignal::new(String::new()));
    settle(typed, name);
    let kept = StoredValue::new((of, projects));
    let asked = move || {
        let name = name.read().trim().to_string();
        let (of, projects) = kept.get_value();
        match name.is_empty() {
            true => view! {
                <Empty title=tr!("code.heritage.exploreTitle") says=tr!("front.code.typesSays") />
            }
            .into_any(),
            false => view! { <Lineage name=name of=of projects=projects /> }.into_any(),
        }
    };
    view! {
        <div class="po-code-asked"><Search words=typed hint=tr!("code.heritage.typeName") /></div>
        {asked}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_type_that_two_answers_name_is_there_once() {
        let of = |name: &str, path: Option<&str>| RelatedType {
            name: name.into(),
            path: path.map(str::to_string),
            depth: None,
        };
        let all = vec![
            of("A", Some("a.rs")),
            of("A", Some("a.rs")),
            of("A", Some("b.rs")),
        ];
        assert_eq!(once(all).len(), 2);
        assert!(Kin::default().is_empty());
    }
}
