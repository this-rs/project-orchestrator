//! The objects that are already made: a scene names one, and hangs others on it.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde_json::Value;

use crate::tree::{self, Node};

/// In the order in which an agent is told of them.
pub const NAMES: [&str; 9] = [
    "agent", "screen", "chip", "flag", "arrow", "server", "document", "node", "step",
];

fn all() -> &'static HashMap<String, Node> {
    static ALL: OnceLock<HashMap<String, Node>> = OnceLock::new();
    ALL.get_or_init(|| {
        let said: Value = serde_json::from_str(include_str!("objects.json")).unwrap_or_default();
        let said = said.as_object().cloned().unwrap_or_default();
        let read = |(name, it): (String, Value)| Some((name, tree::read(&it, false).ok()?));
        said.into_iter().filter_map(read).collect()
    })
}

pub fn of(name: &str) -> Option<&'static Node> {
    // One of them is not made of another one: what is asked while they are read would wait for itself.
    NAMES.contains(&name).then(|| all().get(name))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_name_is_an_object() {
        for name in NAMES {
            assert!(of(name).is_some(), "{name}");
        }
        assert!(of("castle").is_none());
    }
}
