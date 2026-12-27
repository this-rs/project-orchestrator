//! What comes from elsewhere: it is said, so that nobody reads it as what the assistant wrote.

use icondata_lu as lu;
use leptos::prelude::*;
use serde_json::Value;

use super::{answered, said};
use crate::talk::transcript::Went;
use crate::tr;
use crate::ui::{Prose, icon};

/// `https://docs.rs/leptos/latest` is `docs.rs/leptos/latest`.
pub fn short(url: &str) -> String {
    let rest = url.split_once("://").map_or(url, |it| it.1);
    let rest = rest.split(['?', '#']).next().unwrap_or(rest);
    rest.trim_end_matches('/').to_string()
}

/// One leads there only by what leads to a page.
fn leads(url: &str) -> Option<String> {
    let is_page = url.starts_with("https://") || url.starts_with("http://");
    is_page.then(|| url.to_string())
}

fn link(url: &str, says: String) -> AnyView {
    match leads(url) {
        Some(to) => {
            view! { <a href=to target="_blank" rel="noopener noreferrer">{says}</a> }.into_any()
        }
        None => view! { <span>{says}</span> }.into_any(),
    }
}

fn outside(says: String) -> impl IntoView {
    view! { <p class="po-outside">{icon(lu::LuShieldAlert)}{says}</p> }
}

pub fn page(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let url = said(input, "url");
    let prompt = said(input, "prompt").to_string();
    let body = match result.filter(|it| went == Went::Well && !it.trim().is_empty()) {
        Some(text) => {
            let text = Signal::stored(text.to_string());
            view! { {outside(tr!("chatA-tools.web.externalPage"))}<div class="po-from-outside"><Prose text=text /></div> }.into_any()
        }
        None => answered(result, went),
    };
    view! {
        <p class="po-asked">{icon(lu::LuGlobe)}{link(url, short(url))}</p>
        {(!prompt.is_empty()).then(|| view! { <p class="po-hint" dir="auto">{prompt}</p> })}
        {body}
    }
    .into_any()
}

/// What a search gave: `Links: […]` in a text, or a list by itself. And the text around.
fn results(text: &str) -> (Vec<(String, String)>, String) {
    let read = |it: &str| {
        let mut all = serde_json::Deserializer::from_str(it).into_iter::<Value>();
        let value = all.next()?.ok()?;
        Some((value, all.byte_offset()))
    };
    let found = text.find("Links: [").map(|it| it + "Links: ".len());
    let found = found.or_else(|| text.trim_start().starts_with(['[', '{']).then_some(0));
    let Some((value, end)) = found.and_then(|at| read(&text[at..]).map(|it| (it.0, at + it.1)))
    else {
        return (Vec::new(), text.to_string());
    };
    let all = [Some(&value), value.get("results"), value.get("items")];
    let all = all.into_iter().flatten().find_map(Value::as_array);
    let one = |it: &Value| {
        let url = [said(it, "url"), said(it, "link"), said(it, "href")];
        let url = url.into_iter().find(|it| !it.is_empty())?;
        let title = [said(it, "title"), said(it, "name"), url];
        let title = title.into_iter().find(|it| !it.is_empty())?;
        Some((title.to_string(), url.to_string()))
    };
    let all: Vec<_> = all.into_iter().flatten().filter_map(one).collect();
    match all.is_empty() {
        true => (all, text.to_string()),
        false => (all, text[end..].trim().to_string()),
    }
}

pub fn found(input: &Value, result: Option<&str>, went: Went) -> AnyView {
    let query = said(input, "query").to_string();
    let head =
        view! { <p class="po-asked">{icon(lu::LuSearch)}<code dir="auto">{query}</code></p> };
    let Some(text) = result.filter(|it| went == Went::Well && !it.trim().is_empty()) else {
        return view! { {head}{answered(result, went)} }.into_any();
    };
    let (all, rest) = results(text);
    let one = |(title, url): (String, String)| {
        let place = short(&url);
        let place = place.split('/').next().unwrap_or_default().to_string();
        view! { <li>{link(&url, title)}<small>{place}</small></li> }
    };
    view! {
        {head}
        {outside(tr!("chatA-tools.web.externalSearch"))}
        {(!all.is_empty()).then(|| view! { <ol class="po-found-web">{all.into_iter().map(one).collect_view()}</ol> })}
        {(!rest.is_empty()).then(|| view! { <div class="po-from-outside"><Prose text=Signal::stored(rest) /></div> })}
    }
    .into_any()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_found_is_read_however_it_is_given() {
        let said = "Web search results for query: \"x\"\n\nLinks: [{\"title\":\"Un\",\"url\":\"https://a.b/c\"}]\n\nLe texte.";
        let one = ("Un".to_string(), "https://a.b/c".to_string());
        assert_eq!(results(said), (vec![one.clone()], "Le texte.".to_string()));
        let said = "{\"results\":[{\"name\":\"Un\",\"link\":\"https://a.b/c\"},{\"x\":1}]}";
        assert_eq!(results(said), (vec![one], String::new()));
        assert_eq!(results("rien").0, []);
        assert_eq!(
            short("https://docs.rs/leptos/latest/?q=1#a"),
            "docs.rs/leptos/latest"
        );
        // What is not a page is not followed.
        assert_eq!(leads("javascript:alert(1)"), None);
    }
}
