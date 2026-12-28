//! What one began to write and did not send: each conversation has its own, and so has each workspace for the one that has
//! not begun. They are where the React chat keeps them, written the same way: one finds one's words in the other.

use std::collections::HashMap;

use serde_json::{Map, Value};
use uuid::Uuid;

use super::storage;
use crate::api::encoded;

const OF_SESSIONS: &str = "chat-drafts";
const OF_A_WORKSPACE: &str = "chat-draft-workspace:";
const OF_THINGS: &str = "po.chat.names";
/// Past this many, the ones that were written first are forgotten.
const MOST: usize = 50;

/// What a draft is for.
#[derive(Debug, Clone, PartialEq)]
pub enum Of {
    Session(Uuid),
    Workspace(String),
}

fn read(at: &str) -> Option<Value> {
    let kept = storage()?.get_item(at).ok().flatten()?;
    serde_json::from_str(&kept).ok()
}

pub fn kept(of: &Of) -> String {
    let text = match of {
        Of::Session(id) => {
            read(OF_SESSIONS).and_then(|all| Some(all.get(id.to_string())?.as_str()?.to_string()))
        }
        Of::Workspace(slug) => read(&format!("{OF_A_WORKSPACE}{}", encoded(slug)))
            .and_then(|it| Some(it.as_str()?.to_string())),
    };
    text.unwrap_or_default()
}

/// The last one that was written is at the end. An empty one is not kept.
fn put(all: Option<Value>, id: &str, text: &str) -> Map<String, Value> {
    let mut all = match all {
        Some(Value::Object(all)) => all,
        _ => Map::new(),
    };
    all.retain(|key, it| key != id && it.as_str().is_some_and(|it| !it.is_empty()));
    if !text.is_empty() {
        all.insert(id.to_string(), text.into());
    }
    let over = all.len().saturating_sub(MOST);
    all.into_iter().skip(over).collect()
}

/// The others are read again each time: another tab may have written one meanwhile.
pub fn keep(of: &Of, text: &str) {
    let Some(storage) = storage() else { return };
    let _ = match of {
        Of::Session(id) => {
            let all = put(read(OF_SESSIONS), &id.to_string(), text);
            storage.set_item(OF_SESSIONS, &Value::Object(all).to_string())
        }
        Of::Workspace(slug) => {
            let at = format!("{OF_A_WORKSPACE}{}", encoded(slug));
            match text {
                "" => storage.remove_item(&at),
                text => storage.set_item(&at, &Value::from(text).to_string()),
            }
        }
    };
}

/// What the things that the drafts name are called: `plan:0f3c…` and its words.
pub fn names() -> HashMap<(String, String), String> {
    let Some(Value::Object(all)) = read(OF_THINGS) else {
        return HashMap::new();
    };
    let one = |(of, name): (String, Value)| {
        let (kind, id) = of.split_once(':')?;
        Some((
            (kind.to_string(), id.to_string()),
            name.as_str()?.to_string(),
        ))
    };
    all.into_iter().filter_map(one).collect()
}

pub fn names_one(kind: &str, id: &str, name: &str) {
    if let Some(storage) = storage() {
        let all = put(read(OF_THINGS), &format!("{kind}:{id}"), name);
        let _ = storage.set_item(OF_THINGS, &Value::Object(all).to_string());
    }
}

/// When one signs out: what was not sent is not for whoever comes next.
pub fn forget_all() {
    let Some(storage) = storage() else { return };
    let many = storage.length().unwrap_or(0);
    let names = (0..many).filter_map(|n| storage.key(n).ok().flatten());
    let ours = |name: &String| {
        [OF_SESSIONS, OF_THINGS].contains(&name.as_str()) || name.starts_with(OF_A_WORKSPACE)
    };
    for name in names.filter(ours).collect::<Vec<_>>() {
        let _ = storage.remove_item(&name);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn a_draft_does_not_take_the_place_of_another() {
        let all = put(None, "a", "un");
        let all = put(Some(all.into()), "b", "deux");
        let all = put(Some(all.into()), "a", "un, encore ");
        // As it is typed: the space at its end is there too.
        let said: BTreeMap<_, _> = all.iter().map(|(id, it)| (&**id, it.as_str())).collect();
        assert_eq!(
            said,
            BTreeMap::from([("a", Some("un, encore ")), ("b", Some("deux"))])
        );
        assert!(put(Some(put(None, "a", "un").into()), "a", "").is_empty());
        // Whatever somebody else wrote there.
        assert_eq!(put(Some(Value::Null), "a", "un").len(), 1);
        assert_eq!(put(Some(serde_json::json!({"x": 3})), "a", "un").len(), 1);
    }

    #[test]
    fn so_many_are_kept() {
        let mut all = Map::new();
        for n in 0..MOST + 3 {
            all = put(Some(all.into()), &format!("{n:03}"), "un");
        }
        assert_eq!(all.len(), MOST);
        assert!(all.contains_key("052") && !all.contains_key("002"));
    }
}
