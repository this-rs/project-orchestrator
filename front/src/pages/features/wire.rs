//! The three POSTs and their independent checks against the detail and statistics endpoints.
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

pub(super) const AT: &str = "/api/feature-graphs";
pub(super) const RELATIONS: [&str; 4] = ["CALLS", "IMPORTS", "EXTENDS", "IMPLEMENTS"];
pub(super) const KINDS: [&str; 5] = ["function", "file", "struct", "trait", "enum"];
pub(super) const ROLES: [&str; 6] = [
    "entry_point",
    "core_logic",
    "data_model",
    "trait_contract",
    "api_surface",
    "support",
];

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct Graph {
    pub id: Uuid,
    pub name: String,
    pub project_id: Uuid,
    pub description: Option<String>,
    pub entity_count: Option<usize>,
    entry_function: Option<String>,
    build_depth: Option<u32>,
    include_relations: Option<Vec<String>>,
    filter_community: Option<bool>,
}

#[derive(Deserialize)]
pub(super) struct List {
    pub feature_graphs: Vec<Graph>,
    pub count: usize,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct Entity {
    pub entity_type: String,
    pub entity_id: String,
    pub role: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct Detail {
    #[serde(flatten)]
    pub graph: Graph,
    pub entities: Vec<Entity>,
}

#[derive(Deserialize)]
pub(super) struct Statistics {
    id: Uuid,
    entity_count: usize,
}

#[derive(Debug, PartialEq)]
pub(super) enum Invalid {
    Name,
    Entry,
    Depth,
    Entity,
}

pub(super) struct Build<'a> {
    pub entry: &'a str,
    pub depth: &'a str,
    pub included: [bool; 4],
    pub community: bool,
}

#[derive(Debug)]
pub(super) struct Request {
    pub path: String,
    pub body: Value,
    pub project: Uuid,
    graph: Option<Uuid>,
}

pub(super) fn create(
    project: Uuid,
    name: &str,
    description: &str,
    build: Option<Build<'_>>,
) -> Result<Request, Invalid> {
    if name.trim().is_empty() {
        return Err(Invalid::Name);
    }
    let mut body = json!({"project_id": project, "name": name.trim()});
    if !description.trim().is_empty() {
        body["description"] = json!(description.trim());
    }
    let path = if let Some(build) = build {
        let entry = build.entry.trim();
        if entry.is_empty() {
            return Err(Invalid::Entry);
        }
        let depth = build.depth.parse::<u32>().map_err(|_| Invalid::Depth)?;
        if !(1..=5).contains(&depth) {
            return Err(Invalid::Depth);
        }
        let selected: Vec<_> = RELATIONS
            .into_iter()
            .zip(build.included)
            .filter_map(|(name, on)| on.then_some(name))
            .collect();
        body["entry_function"] = json!(entry);
        body["depth"] = json!(depth);
        // As in the React form, selecting none leaves the choice to the server.
        if !selected.is_empty() {
            body["include_relations"] = json!(selected);
        }
        body["filter_community"] = json!(build.community);
        format!("{AT}/auto-build")
    } else {
        AT.to_string()
    };
    Ok(Request {
        path,
        body,
        project,
        graph: None,
    })
}

pub(super) fn add(graph: &Graph, kind: &str, id: &str, role: &str) -> Result<Request, Invalid> {
    if id.trim().is_empty()
        || !KINDS.contains(&kind)
        || (!role.is_empty() && !ROLES.contains(&role))
    {
        return Err(Invalid::Entity);
    }
    let mut body = json!({"entity_type":kind, "entity_id":id.trim()});
    if !role.is_empty() {
        body["role"] = json!(role);
    }
    Ok(Request {
        path: format!("{AT}/{}/entities", graph.id),
        body,
        project: graph.project_id,
        graph: Some(graph.id),
    })
}

impl Request {
    /// Adding an entity returns an acknowledgement. Creation returns the graph itself.
    pub fn graph_id(&self, answer: &Value) -> Option<Uuid> {
        if let Some(id) = self.graph {
            (answer["added"] == true
                && answer["feature_graph_id"] == json!(id)
                && answer["entity_type"] == self.body["entity_type"]
                && answer["role"] == self.body["role"])
                .then_some(id)
        } else {
            answer["id"].as_str()?.parse().ok()
        }
    }

    pub fn verified(&self, answer: &Value, read: &Detail, stats: &Statistics) -> bool {
        let graph = &read.graph;
        if self.graph_id(answer) != Some(graph.id)
            || self.project != graph.project_id
            || stats.id != graph.id
            || stats.entity_count != read.entities.len()
            || graph.entity_count != Some(read.entities.len())
        {
            return false;
        }
        let contains = |kind: &str, id: &str, role: Option<&str>| {
            let mut matching = read.entities.iter().filter(|entity| {
                entity.entity_type.eq_ignore_ascii_case(kind) && entity.entity_id == id
            });
            let one = matching
                .next()
                .is_some_and(|entity| role.is_none_or(|role| entity.role.as_deref() == Some(role)));
            one && matching.next().is_none()
        };
        if self.graph.is_some() {
            // The server resolves a relative file path against this project's root.
            let Some(id) = answer["entity_id"].as_str().filter(|id| !id.is_empty()) else {
                return false;
            };
            let kind = self.body["entity_type"].as_str().unwrap_or_default();
            return (kind == "file" || self.body["entity_id"] == id)
                && contains(kind, id, self.body["role"].as_str());
        }
        if self.body["name"] != graph.name
            || self.body["description"].as_str() != graph.description.as_deref()
        {
            return false;
        }
        if let Some(entry) = self.body["entry_function"].as_str() {
            graph.entry_function.as_deref() == Some(entry)
                && self.body["depth"] == json!(graph.build_depth)
                && self.body["include_relations"] == json!(graph.include_relations)
                && self.body["filter_community"] == json!(graph.filter_community)
                && contains("function", entry, Some("entry_point"))
        } else {
            graph.entry_function.is_none() && read.entities.is_empty()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Graph {
        serde_json::from_value(json!({"id":Uuid::from_u128(1),"project_id":Uuid::nil(),"name":"Search","entity_count":0})).unwrap()
    }
    fn check(request: &Request, receipt: &Value, detail: &Detail) -> bool {
        let stats = Statistics {
            id: detail.graph.id,
            entity_count: detail.entities.len(),
        };
        request.verified(receipt, detail, &stats)
    }

    #[test]
    fn empty_graph_needs_a_name_and_a_real_read_in_the_same_project() {
        let id = Uuid::nil();
        assert_eq!(create(id, " ", "", None).unwrap_err(), Invalid::Name);
        let sent = create(id, " Search ", "  ", None).unwrap();
        assert_eq!(sent.path, "/api/feature-graphs");
        assert_eq!(sent.body, json!({"name":"Search","project_id":id}));
        let mut detail = Detail {
            graph: sample(),
            entities: vec![],
        };
        let receipt = json!({"id":detail.graph.id});
        assert!(check(&sent, &receipt, &detail));
        detail.graph.project_id = Uuid::from_u128(3);
        assert!(!check(&sent, &receipt, &detail));
    }

    #[test]
    fn build_matches_the_react_options_and_checks_the_persisted_entry() {
        let build = Build {
            entry: " run ",
            depth: "2",
            included: [true, true, false, false],
            community: false,
        };
        let sent = create(Uuid::nil(), "Search", " Local ", Some(build)).unwrap();
        assert_eq!(sent.path, "/api/feature-graphs/auto-build");
        assert_eq!(
            sent.body,
            json!({"name":"Search","project_id":Uuid::nil(),"description":"Local",
            "entry_function":"run","depth":2,"include_relations":["CALLS","IMPORTS"],"filter_community":false})
        );
        let mut detail: Detail = serde_json::from_value(json!({
            "id":sample().id,"name":"Search","project_id":Uuid::nil(),"description":"Local",
            "entry_function":"run","build_depth":2,"include_relations":["CALLS","IMPORTS"],
            "filter_community":false,"entity_count":1,
            "entities":[{"entity_type":"Function","entity_id":"run","role":"entry_point"}]
        }))
        .unwrap();
        let receipt = json!({"id":detail.graph.id});
        assert!(check(&sent, &receipt, &detail));
        detail.graph.filter_community = Some(true);
        assert!(!check(&sent, &receipt, &detail));
    }

    #[test]
    fn no_explicit_relations_uses_server_defaults_and_depth_is_bounded() {
        let send = |entry, depth| {
            create(
                Uuid::nil(),
                "Search",
                "",
                Some(Build {
                    entry,
                    depth,
                    included: [false; 4],
                    community: true,
                }),
            )
        };
        assert_eq!(send(" ", "2").unwrap_err(), Invalid::Entry);
        assert_eq!(send("run", "6").unwrap_err(), Invalid::Depth);
        assert!(
            send("run", "5")
                .unwrap()
                .body
                .get("include_relations")
                .is_none()
        );
    }

    #[test]
    fn adding_files_uses_the_canonical_path_and_checks_a_single_membership() {
        let graph = sample();
        let sent = add(&graph, "file", " src/api.rs ", "support").unwrap();
        assert_eq!(
            sent.path,
            format!("/api/feature-graphs/{}/entities", graph.id)
        );
        assert_eq!(
            sent.body,
            json!({"entity_type":"file","entity_id":"src/api.rs","role":"support"})
        );
        let receipt = json!({"added":true,"feature_graph_id":graph.id,"entity_type":"file",
            "entity_id":"/project/src/api.rs","role":"support"});
        let mut detail = Detail {
            graph,
            entities: vec![Entity {
                entity_type: "File".into(),
                entity_id: "/project/src/api.rs".into(),
                role: Some("support".into()),
            }],
        };
        detail.graph.entity_count = Some(1);
        assert!(check(&sent, &receipt, &detail));
        assert!(!sent.verified(
            &receipt,
            &detail,
            &Statistics {
                id: detail.graph.id,
                entity_count: 0
            }
        ));
        detail.entities.push(detail.entities[0].clone());
        detail.graph.entity_count = Some(2);
        assert!(!check(&sent, &receipt, &detail));
    }

    #[test]
    fn optional_role_is_absent_and_failed_acknowledgements_are_rejected() {
        for kind in KINDS {
            let sent = add(&sample(), kind, "read", "").unwrap();
            assert_eq!(sent.body, json!({"entity_type":kind,"entity_id":"read"}));
            assert!(
                sent.graph_id(
                    &json!({"added":false,"feature_graph_id":sample().id,"entity_type":kind})
                )
                .is_none()
            );
        }
        assert_eq!(
            add(&sample(), "function", " ", "").unwrap_err(),
            Invalid::Entity
        );
    }
}
