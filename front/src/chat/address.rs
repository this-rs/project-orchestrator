//! What the chat says in the address, whatever else is in it.

use uuid::Uuid;

use super::View;

const WHICH: &str = "chat";
const HOW: &str = "chatView";

fn parts(search: &str) -> impl Iterator<Item = (&str, &str)> {
    let parts = search.trim_start_matches('?').split('&');
    parts
        .filter(|part| !part.is_empty())
        .map(|part| part.split_once('=').unwrap_or((part, "")))
}

/// The conversation that an address asks for, and how. What is not one asks for nothing.
pub fn asked(search: &str) -> (Option<Uuid>, View) {
    let find = |name: &str| parts(search).find(|it| it.0 == name).map(|it| it.1);
    // As the server writes them, and nothing else that would do for one.
    let id = find(WHICH).filter(|it| it.len() == 36);
    let view = match find(HOW) {
        Some("open") => View::Beside,
        Some("fullscreen") => View::Whole,
        _ => View::Closed,
    };
    (id.and_then(|it| it.parse().ok()), view)
}

/// The same address with this, and all the rest of it as it was.
pub fn with(search: &str, id: Option<Uuid>, view: View) -> String {
    let rest = parts(search).filter(|(name, _)| !matches!(*name, WHICH | HOW));
    let mut all: Vec<String> = rest
        .map(|(name, value)| match value {
            "" => name.to_string(),
            value => format!("{name}={value}"),
        })
        .collect();
    all.extend(id.map(|id| format!("{WHICH}={id}")));
    match view {
        View::Closed => {}
        View::Beside => all.push(format!("{HOW}=open")),
        View::Whole => all.push(format!("{HOW}=fullscreen")),
    }
    match all.is_empty() {
        true => String::new(),
        false => format!("?{}", all.join("&")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_address_keeps_the_conversation_and_what_was_there() {
        let id = Uuid::from_u128(7);
        let search = with("?q=un%20mot&project=po", Some(id), View::Whole);
        assert_eq!(
            search,
            format!("?q=un%20mot&project=po&chat={id}&chatView=fullscreen")
        );
        assert_eq!(asked(&search), (Some(id), View::Whole));
        // Closed, it is still there: it opens again on the same one.
        let closed = with(&search, Some(id), View::Closed);
        assert_eq!(asked(&closed), (Some(id), View::Closed));
        assert_eq!(with(&closed, None, View::Closed), "?q=un%20mot&project=po");
        assert_eq!(with(&format!("?chat={id}"), None, View::Closed), "");
    }

    #[test]
    fn what_is_not_a_conversation_opens_none() {
        for search in [
            "",
            "?",
            "?chat=",
            "?chat=tout",
            "?chat=../../x&chatView=huge",
        ] {
            assert_eq!(asked(search), (None, View::Closed), "{search}");
        }
        let id = Uuid::from_u128(7);
        let bare = id.simple().to_string();
        assert_eq!(asked(&format!("?chat={bare}")).0, None);
    }
}
