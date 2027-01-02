//! How the code is laid out: seen from above, folder by folder, then what the others lean on, and what it is written in.

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::code::{Architecture, KeyFile, Language, Module};
use po_contract::events::EntityType;
use po_scene::structure::Code as Asked;

use super::{FileRow, Of, PickOne};
use crate::api::{self, with_query};
use crate::live;
use crate::pages::operations::show;
use crate::reading::reading;
use crate::shell::Here;
use crate::ui::{
    CodeFromAbove, Empty, Fact, Gauge, Gauges, ListGroup, Row, Rows, Section, percent,
};
use crate::{tr, trn};

/// The languages that are named one by one; the others are few files.
const LANGUAGES: usize = 8;

/// The project that a file is of: the one whose directory is the closest.
pub(super) fn owner(path: &str, projects: &[Of]) -> Option<Of> {
    let holds = projects
        .iter()
        .filter(|it| super::inside(path, &it.root) != path);
    holds.max_by_key(|it| it.root.len()).cloned()
}

#[component]
pub fn Above(of: Option<Of>, projects: Vec<Of>, picked: RwSignal<String>) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let slug = StoredValue::new(of.as_ref().map(|it| it.slug.clone()));
    let read = reading(move || {
        live.follow(EntityType::Project);
        let (slug, workspace) = (slug.get_value(), here.slug.read());
        let workspace = slug.is_none().then_some(&**workspace);
        let query = [
            ("project_slug", slug.as_deref()),
            ("workspace_slug", workspace),
        ];
        let at = with_query("/api/code/architecture", &query);
        async move { api::get::<Architecture>(&at).await }
    });
    let all = StoredValue::new(projects.clone());
    let one = StoredValue::new(of.clone());
    let scene = of.map(|it| {
        let asked = Asked {
            title: it.name,
            project: it.slug,
            ..Asked::default()
        };
        view! { <div class="po-code-above"><CodeFromAbove asked=asked /></div> }
    });
    let pick = scene.is_none().then(|| {
        view! {
            <Section title=tr!("front.code.fromAbove")>
                <PickOne projects=projects picked=picked says=tr!("front.code.fromAboveOne") />
            </Section>
        }
    });
    let laid = show(read, move |it| {
        if it.total_files == 0 {
            return view! {
                <Empty title=tr!("code.architectureTab.noData") says=tr!("code.architectureTab.noDataDescription") />
            }
            .into_any();
        }
        laid_out(it, one.get_value(), all.get_value()).into_any()
    });
    view! { {scene}{laid}{pick} }
}

fn laid_out(it: Architecture, one: Option<Of>, projects: Vec<Of>) -> impl IntoView {
    let whole = it.total_files;
    let gauge = |name: String, n: usize, means: String| Gauge {
        name,
        says: n.into_any(),
        level: None,
        means,
    };
    let functions = it.languages.iter().map(|it| it.function_count).sum();
    let types = it.languages.iter().map(|it| it.struct_count).sum();
    let numbers = vec![
        gauge(tr!("code.architectureTab.files"), whole, String::new()),
        gauge(tr!("front.code.functions"), functions, String::new()),
        gauge(tr!("front.code.typesCount"), types, String::new()),
        gauge(
            tr!("code.architectureTab.languages"),
            it.languages.len(),
            String::new(),
        ),
    ];
    let are_mixed = one.is_none();
    let key = |file: KeyFile| {
        let of = one.clone().or_else(|| owner(&file.path, &projects));
        let of = of.unwrap_or_default();
        let project = Some(of.name.clone()).filter(|it| are_mixed && !it.is_empty());
        let leans = trn!(
            "code.counts.dependent.one",
            "code.counts.dependent.other",
            file.dependents
        );
        let uses = trn!(
            "code.counts.import.one",
            "code.counts.import.other",
            file.imports
        );
        view! {
            <FileRow of=of path=file.path project=project facts=ViewFnOnce::from(move || view! {
                <Fact drawing=lu::LuArrowDownToLine says=leans /><Fact drawing=lu::LuArrowUpFromLine says=uses />
            }) />
        }
    };
    let keys = it.key_files.into_iter().map(key).collect_view();
    let mut languages = it.languages;
    languages.sort_by_key(|it| std::cmp::Reverse(it.file_count));
    let shown = languages.len().min(LANGUAGES);
    let language = |it: Language| {
        let share = it.file_count as f64 / whole.max(1) as f64;
        let files = trn!(
            "code.counts.file.one",
            "code.counts.file.other",
            it.file_count
        );
        let holds = trn!(
            "code.counts.function.one",
            "code.counts.function.other",
            it.function_count
        );
        view! {
            <li><span>{it.language}</span>
                <span class="po-level" aria-hidden="true"><span style=format!("width:{}", percent(share))></span></span>
                <small>{files}" · "{holds}</small></li>
        }
    };
    let languages = languages
        .into_iter()
        .take(shown)
        .map(language)
        .collect_view();
    let count = it.modules.len();
    let module = |it: Module| {
        let files = trn!("code.counts.file.one", "code.counts.file.other", it.files);
        let holds = trn!(
            "code.counts.function.one",
            "code.counts.function.other",
            it.functions
        );
        view! { <Row title=it.path facts=ViewFnOnce::from(move || view! { <Fact says=files /><Fact says=holds /> }) /> }
    };
    let modules = it.modules.into_iter().map(module).collect_view();
    view! {
        <div class="po-code-numbers"><Gauges all=numbers /></div>
        <Section title=tr!("code.architectureTab.keyFiles") says=tr!("code.architectureTab.keyFilesDescription")>
            <Rows label=tr!("code.architectureTab.keyFiles")>{keys}</Rows>
        </Section>
        <Section title=tr!("code.architectureTab.languages")><ul class="po-code-languages">{languages}</ul></Section>
        {(count > 0).then(|| view! {
            <div class="po-section"><ListGroup title=tr!("code.architectureTab.modules") count=count open=Signal::stored(false)>{modules}</ListGroup></div>
        })}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_of_the_project_whose_directory_is_the_closest() {
        let of = |slug: &str, root: &str| Of {
            slug: slug.into(),
            name: slug.into(),
            root: root.into(),
        };
        let all = [
            of("whole", "~/work/po"),
            of("front", "~/work/po/front"),
            of("none", ""),
        ];
        let slug = |path| owner(path, &all).map(|it| it.slug);
        assert_eq!(
            slug("/home/a/work/po/front/src/app.rs").as_deref(),
            Some("front")
        );
        assert_eq!(slug("/home/a/work/po/src/lib.rs").as_deref(), Some("whole"));
        assert_eq!(slug("/elsewhere/lib.rs"), None);
    }
}
