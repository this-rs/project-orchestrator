//! Addresses in the standalone package and the transitional two-client build.

use icondata_core::Icon;
use icondata_lu as lu;
use po_contract::workspaces::ProjectProfile;

use crate::tr;

/// The package can also be installed alone. Both variants use this base.
pub const BASE: &str = "/next";

thread_local! {
    static STANDALONE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Only advertise the legacy application when the server explicitly
/// confirms that this is a mixed package. A failed fetch, missing marker
/// or malformed response must leave navigation inside Leptos.
pub async fn detect_mode() {
    #[derive(serde::Deserialize)]
    struct Mode {
        leptos_only: bool,
    }
    let mode = crate::api::open::<Mode>(
        gloo_net::http::Method::GET,
        "/next/po-mode.json",
        None::<&()>,
    )
    .await;
    STANDALONE.set(match mode {
        Ok(mode) => mode.leptos_only,
        Err(_) => true,
    });
}

pub fn standalone() -> bool {
    STANDALONE.get()
}

/// Legacy unscoped links ask the person to choose their workspace first.
/// The query can select a known concept, never an arbitrary return URL.
pub fn landing() -> Concept {
    let desired = leptos_router::hooks::use_query_map();
    use leptos::prelude::GetUntracked;
    let desired = desired.get_untracked().get("open");
    landing_for(desired.as_deref(), standalone())
}

fn landing_for(desired: Option<&str>, standalone: bool) -> Concept {
    match desired {
        Some("code") => Code,
        Some("today") => Today,
        Some("projects") => Projects,
        Some("plans") => Plans,
        Some("tasks") => Tasks,
        Some("notes") => Notes,
        Some("milestones") => Objectives,
        _ if standalone => Overview,
        _ => Decisions,
    }
}

/// What a workspace has a screen for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Concept {
    Overview,
    Today,
    Trajectory,
    Projects,
    Objectives,
    Plans,
    Tasks,
    Notes,
    Decisions,
    Proposals,
    Documents,
    Activity,
    Automation,
    Triggers,
    Personas,
    Skills,
    Protocols,
    Code,
    FeatureGraphs,
    Architecture,
    Deployments,
    Sharing,
    McpFederation,
    NeuralRouting,
    Admin,
}

use Concept::*;

pub struct Group {
    pub id: &'static str,
    pub items: &'static [Concept],
    /// Folded until somebody opens it, or is on one of its screens.
    pub folded: bool,
}

pub const GROUPS: [Group; 5] = [
    Group {
        id: "work",
        items: &[
            Overview, Today, Trajectory, Projects, Objectives, Plans, Tasks,
        ],
        folded: false,
    },
    Group {
        id: "memory",
        items: &[Notes, Decisions, Proposals, Documents],
        folded: false,
    },
    Group {
        id: "assistants",
        items: &[Activity, Automation, Triggers, Personas, Skills, Protocols],
        folded: false,
    },
    Group {
        id: "code",
        items: &[Code, FeatureGraphs, Architecture, Deployments],
        folded: false,
    },
    Group {
        id: "system",
        items: &[Sharing, McpFederation, NeuralRouting, Admin],
        folded: true,
    },
];

impl Group {
    pub fn title(&self) -> String {
        match self.id {
            "work" => tr!("nav.groups.work"),
            "memory" => tr!("nav.groups.memory"),
            "assistants" => tr!("nav.groups.assistants"),
            "code" => tr!("nav.groups.code"),
            _ => tr!("nav.groups.system"),
        }
    }
}

impl Concept {
    /// Preserve access to the full legacy tools in installations that
    /// still ship both clients while standalone coverage is qualified.
    pub fn is_here(self) -> bool {
        if standalone() {
            return true;
        }
        matches!(
            self,
            Overview
                | Decisions
                | Notes
                | Proposals
                | Documents
                | Tasks
                | Plans
                | Projects
                | Objectives
                | Skills
        )
    }

    pub const fn segment(self) -> &'static str {
        match self {
            Overview => "overview",
            Today => "today",
            Trajectory => "trajectory",
            Projects => "projects",
            Objectives => "milestones",
            Plans => "plans",
            Tasks => "tasks",
            Notes => "notes",
            Decisions => "decisions",
            Proposals => "rfcs",
            Documents => "documents",
            Activity => "activity",
            Automation => "pipelines",
            Triggers => "triggers",
            Personas => "personas",
            Skills => "skills",
            Protocols => "protocols",
            Code => "code",
            FeatureGraphs => "feature-graphs",
            Architecture => "architecture",
            Deployments => "deployments",
            Sharing => "sharing",
            McpFederation => "mcp-federation",
            NeuralRouting => "neural-routing",
            Admin => "admin",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            Overview => lu::LuHouse,
            Today => lu::LuCalendar,
            Trajectory => lu::LuGitBranch,
            Projects => lu::LuBox,
            Objectives => lu::LuFlag,
            Plans => lu::LuClipboardList,
            Tasks => lu::LuSquareCheck,
            Notes => lu::LuFileText,
            Decisions => lu::LuScale,
            Proposals => lu::LuScrollText,
            Documents => lu::LuFiles,
            Activity => lu::LuRadio,
            Automation => lu::LuActivity,
            Triggers => lu::LuZap,
            Personas => lu::LuUsers,
            Skills => lu::LuBrain,
            Protocols => lu::LuWorkflow,
            Code => lu::LuCode,
            FeatureGraphs => lu::LuNetwork,
            Architecture => lu::LuBlocks,
            Deployments => lu::LuRocket,
            Sharing => lu::LuShare2,
            McpFederation => lu::LuPlug,
            NeuralRouting => lu::LuRoute,
            Admin => lu::LuSettings,
        }
    }

    pub fn name(self) -> String {
        match self {
            Overview => tr!("nav.concepts.overview"),
            Today => tr!("nomenclature.today.plural"),
            Trajectory => tr!("nav.concepts.trajectory"),
            Projects => tr!("nav.concepts.projects"),
            Objectives => tr!("nav.concepts.objectives"),
            Plans => tr!("nav.concepts.plans"),
            Tasks => tr!("nav.concepts.tasks"),
            Notes => tr!("nav.concepts.notes"),
            Decisions => tr!("nav.concepts.decisions"),
            Proposals => tr!("nav.concepts.proposals"),
            Documents => tr!("nav.concepts.documents"),
            Activity => tr!("nav.concepts.activity"),
            Automation => tr!("nav.concepts.automation"),
            Triggers => tr!("nav.concepts.triggers"),
            Personas => tr!("nav.concepts.personas"),
            Skills => tr!("nav.concepts.skills"),
            Protocols => tr!("nav.concepts.protocols"),
            Code => tr!("nav.concepts.code"),
            FeatureGraphs => tr!("nav.concepts.featureGraphs"),
            Architecture => tr!("nav.concepts.architecture"),
            Deployments => tr!("nav.concepts.deployments"),
            Sharing => tr!("nav.concepts.sharing"),
            McpFederation => tr!("nav.concepts.mcpFederation"),
            NeuralRouting => tr!("nav.concepts.neuralRouting"),
            Admin => tr!("nav.concepts.admin"),
        }
    }

    /// Of use only where there is code.
    pub const fn is_about_code(self) -> bool {
        matches!(self, Code | FeatureGraphs | Architecture | Deployments)
    }

    /// Its list, wherever it is: the whole address.
    pub fn at(self, workspace: &str) -> String {
        in_workspace(self.is_here(), workspace, self.segment())
    }

    /// Management screens belong to Leptos in both distributions, even
    /// when the default list for this concept still belongs to React.
    pub fn manage_at(self, workspace: &str) -> String {
        in_workspace(true, workspace, &format!("{}/manage", self.segment()))
    }

    /// One of them.
    pub fn one_at(self, workspace: &str, id: &str) -> String {
        let id = crate::api::encoded(id);
        in_workspace(
            self.is_here(),
            workspace,
            &format!("{}/{id}", self.segment()),
        )
    }
}

/// An address of these screens, as the router takes it.
pub fn within(at: &str) -> &str {
    at.strip_prefix(BASE).unwrap_or(at)
}

pub fn in_workspace(here: bool, workspace: &str, rest: &str) -> String {
    let base = if here { BASE } else { "" };
    format!("{base}/workspace/{}/{rest}", crate::api::encoded(workspace))
}

pub fn explore_skills(workspace: &str) -> String {
    in_workspace(true, workspace, "skills/explore")
}

pub fn explore_skill(workspace: &str, id: uuid::Uuid) -> String {
    format!("{}/{id}", explore_skills(workspace))
}

/// What a menu shows of a group: the screens about code only where a project has some. A list of projects that could not be
/// read hides nothing.
pub fn shown(group: &Group, profiles: Option<&[ProjectProfile]>) -> Vec<Concept> {
    let code = profiles.is_none_or(|all| all.contains(&ProjectProfile::Software));
    let items = group.items.iter().copied();
    items
        .filter(|it| standalone() || *it != Today)
        .filter(|it| code || !it.is_about_code())
        .collect()
}

/// The objectives of the projects have an address of their own, as in React.
pub const OF_A_PROJECT: &str = "project-milestones";

/// What an address of a workspace shows, and whether it shows one of them. A workspace opens on its decisions.
pub fn shown_at(path: &str) -> (Option<Concept>, bool) {
    let path = path.split(['?', '#']).next().unwrap_or_default();
    let (_, rest) = path.split_once("/workspace/").unwrap_or_default();
    let mut parts = rest.split('/').filter(|part| !part.is_empty()).skip(1);
    let list = match parts.next() {
        Some(OF_A_PROJECT) => Objectives.segment(),
        Some("chat") => Activity.segment(),
        Some(list) => list,
        None => Decisions.segment(),
    };
    let mut all = GROUPS.iter().flat_map(|group| group.items);
    let concept = all.find(|it| it.segment() == list);
    let detail = match (concept, parts.next()) {
        (Some(&Skills), Some("explore" | "manage")) => parts.next().is_some(),
        (_, name) => name.is_some(),
    };
    (concept.copied(), detail)
}

/// What an address shows, by its kind and its name on the wire: the other way round of [`of_entity`]. A project and a
/// workspace are called there by their slug. None: it is a list, or nothing that has a name of its own.
pub fn entity_at(path: &str) -> Option<(&'static str, String)> {
    let path = path.split(['?', '#']).next()?;
    let rest = within(path).strip_prefix("/workspace/")?;
    let parts: Vec<_> = rest.split('/').filter(|it| !it.is_empty()).collect();
    let (list, id) = match parts[..] {
        [slug, list] if list == Overview.segment() => {
            return Some(("workspace", crate::api::decoded(slug)));
        }
        [_, "skills", "manage" | "explore"] => return None,
        [_, "skills", "explore", id] => ("skills", id),
        [_, list, id] => (list, id),
        _ => return None,
    };
    let kind = match list {
        OF_A_PROJECT => "milestone",
        "chat" | "activity" => "conversation",
        _ => {
            let kinds = [
                (Decisions, "decision"),
                (Notes, "note"),
                (Proposals, "rfc"),
                (Tasks, "task"),
                (Plans, "plan"),
                (Personas, "persona"),
                (Skills, "skill"),
                (Protocols, "protocol"),
                (Projects, "project"),
            ];
            kinds.into_iter().find(|it| it.0.segment() == list)?.1
        }
    };
    Some((kind, crate::api::decoded(id)))
}

/// Where a thing is shown, by what it is called on the wire. None: it has no screen (a function, a trait).
pub fn of_entity(workspace: &str, kind: &str, id: &str) -> Option<String> {
    match kind.to_ascii_lowercase().as_str() {
        "decision" => Some(Decisions.one_at(workspace, id)),
        "note" => Some(Notes.one_at(workspace, id)),
        "rfc" => Some(Proposals.one_at(workspace, id)),
        "task" => Some(Tasks.one_at(workspace, id)),
        "plan" => Some(Plans.one_at(workspace, id)),
        "workspace_milestone" => Some(Objectives.one_at(workspace, id)),
        "milestone" => {
            let one = format!("{OF_A_PROJECT}/{}", crate::api::encoded(id));
            Some(in_workspace(Objectives.is_here(), workspace, &one))
        }
        "chat_session" | "conversation" if standalone() => Some(Activity.one_at(workspace, id)),
        "persona" if standalone() => Some(Personas.one_at(workspace, id)),
        // A project has its name in its address, and not its number.
        "project" if uuid::Uuid::parse_str(id).is_err() => Some(Projects.one_at(workspace, id)),
        // The screen of the code opens the history of the file.
        "file" => {
            let file = format!("code?file={}", crate::api::encoded(id));
            Some(in_workspace(Code.is_here(), workspace, &file))
        }
        "skill" => Some(Skills.one_at(workspace, id)),
        "protocol" => Some(Protocols.one_at(workspace, id)),
        "feature_graph" => Some(FeatureGraphs.one_at(workspace, id)),
        "chat_session" => {
            let one = format!("chat/{}", crate::api::encoded(id));
            Some(in_workspace(false, workspace, &one))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_screen_that_came_is_here_and_the_others_are_where_they_were() {
        assert_eq!(Decisions.at("atelier"), "/next/workspace/atelier/decisions");
        assert_eq!(Personas.at("atelier"), "/workspace/atelier/personas");
        assert_eq!(
            Decisions.one_at("a b", "x/y"),
            "/next/workspace/a%20b/decisions/x%2Fy"
        );
    }

    #[test]
    fn an_address_says_what_one_looks_at() {
        let at = |rest: &str| shown_at(&format!("/next/workspace/atelier{rest}"));
        assert_eq!(at(""), (Some(Decisions), false));
        assert_eq!(at("/milestones"), (Some(Objectives), false));
        let one = of_entity("atelier", "milestone", "x").unwrap();
        assert_eq!(one, "/next/workspace/atelier/project-milestones/x");
        assert_eq!(shown_at(&one), (Some(Objectives), true));
        assert_eq!(at("/nowhere"), (None, false));
    }

    #[test]
    fn what_is_about_code_leaves_where_there_is_none() {
        let code = &GROUPS[3];
        assert!(shown(code, Some(&[ProjectProfile::Work])).is_empty());
        assert_eq!(
            shown(
                code,
                Some(&[ProjectProfile::Work, ProjectProfile::Software])
            )
            .len(),
            4
        );
        assert_eq!(shown(code, None).len(), 4);
        assert_eq!(shown(&GROUPS[0], Some(&[])).len(), 6);
    }

    #[test]
    fn a_thing_leads_to_its_screen_when_it_has_one() {
        let of = |kind, id| of_entity("w", kind, id);
        assert_eq!(
            of("decision", "d").as_deref(),
            Some("/next/workspace/w/decisions/d")
        );
        assert_eq!(
            of("File", "src/a.rs").as_deref(),
            Some("/workspace/w/code?file=src%2Fa.rs")
        );
        assert_eq!(
            of("Task", "t").as_deref(),
            Some("/next/workspace/w/tasks/t")
        );
        assert_eq!(
            of("Skill", "s").as_deref(),
            Some("/next/workspace/w/skills/s")
        );
        assert_eq!(of("Function", "main"), None);
    }

    #[test]
    fn an_address_leads_back_to_the_thing_that_it_shows() {
        for kind in [
            "decision",
            "note",
            "rfc",
            "task",
            "plan",
            "milestone",
            "skill",
        ] {
            let at = of_entity("a b", kind, "x/y").unwrap();
            assert_eq!(entity_at(&at), Some((kind, "x/y".to_string())), "{at}");
        }
        let at = |path: &str| entity_at(path);
        let one = |kind, id: &str| Some((kind, id.to_string()));
        assert_eq!(at("/workspace/w/chat/c?x=1#fin"), one("conversation", "c"));
        assert_eq!(at("/next/workspace/w/projects/po"), one("project", "po"));
        assert_eq!(
            at("/next/workspace/a%20b/overview"),
            one("workspace", "a b")
        );
        // A list, a part of a thing, an objective of a workspace, and what is not one of these addresses.
        for path in [
            "/workspace/w/plans",
            "/workspace/w/plans/p/runner",
            "/workspace/w/milestones/m",
            "/workspaces",
            "/",
            "",
        ] {
            assert_eq!(at(path), None, "{path}");
        }
    }

    #[test]
    fn unscoped_bookmarks_never_choose_an_arbitrary_address() {
        assert_eq!(landing_for(Some("tasks"), true), Tasks);
        assert_eq!(landing_for(Some("//example.org"), true), Overview);
        assert_eq!(landing_for(None, false), Decisions);
        assert_eq!(landing_for(None, true), Overview);
    }

    #[test]
    fn management_links_stay_in_leptos_with_or_without_the_legacy_client() {
        let before = STANDALONE.get();
        for standalone in [false, true] {
            STANDALONE.set(standalone);
            for (concept, segment) in [
                (Skills, "skills"),
                (Personas, "personas"),
                (Protocols, "protocols"),
                (FeatureGraphs, "feature-graphs"),
                (Triggers, "triggers"),
            ] {
                assert_eq!(
                    concept.manage_at("one/two"),
                    format!("/next/workspace/one%2Ftwo/{segment}/manage")
                );
                let base = if standalone || concept == Skills {
                    "/next"
                } else {
                    ""
                };
                assert_eq!(
                    concept.at("one/two"),
                    format!("{base}/workspace/one%2Ftwo/{segment}")
                );
            }
        }
        STANDALONE.set(before);
    }

    #[test]
    fn skill_lists_are_not_entities_and_both_details_name_the_same_skill() {
        let before = STANDALONE.get();
        let id = uuid::Uuid::from_u128(17);
        for alone in [false, true] {
            STANDALONE.set(alone);
            let scope = "one/two";
            let root = "/next/workspace/one%2Ftwo/skills";
            assert_eq!(explore_skills(scope), format!("{root}/explore"));
            assert_eq!(explore_skill(scope, id), format!("{root}/explore/{id}"));
            for url in [
                Skills.at(scope),
                Skills.manage_at(scope),
                format!("{}?view=shared", explore_skills(scope)),
            ] {
                assert_eq!(shown_at(&url), (Some(Skills), false));
                assert_eq!(entity_at(&url), None);
            }
            for url in [
                Skills.one_at(scope, &id.to_string()),
                explore_skill(scope, id),
            ] {
                assert_eq!(shown_at(&url), (Some(Skills), true));
                assert_eq!(entity_at(&url), Some(("skill", id.to_string())));
            }
        }
        STANDALONE.set(before);
    }

    #[test]
    fn standalone_does_not_offer_links_to_the_other_client() {
        STANDALONE.set(true);
        let all: Vec<_> = GROUPS.iter().flat_map(|group| shown(group, None)).collect();
        assert_eq!(
            of_entity("w", "file", "src/lib.rs").as_deref(),
            Some("/next/workspace/w/code?file=src%2Flib.rs")
        );
        assert_eq!(
            of_entity("w", "chat_session", "c").as_deref(),
            Some("/next/workspace/w/activity/c")
        );
        for concept in &all {
            assert!(concept.at("w").starts_with("/next/workspace/w/"));
            assert_eq!(shown_at(&concept.at("w")), (Some(*concept), false));
        }
        STANDALONE.set(false);
        assert!(all.contains(&Overview));
        assert!(all.contains(&Notes));
        assert_eq!(all.len(), 25);
    }

    #[test]
    fn every_group_has_its_screens_once() {
        let mut seen = Vec::new();
        for concept in GROUPS.iter().flat_map(|group| group.items) {
            assert!(!seen.contains(concept), "{concept:?}");
            seen.push(*concept);
        }
        assert_eq!(seen.len(), 25);
    }
}
