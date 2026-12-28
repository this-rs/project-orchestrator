//! What a conversation goes without, and whose doing it is: this server, the engine of PO, the model, or nobody measured it.
//! What is unknown is never said to be missing.

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::engines::{Capabilities, Verdict};

use super::Target;
use crate::tr;
use crate::ui::{Opens, icon};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Whose {
    /// Somebody can put it there.
    Server,
    /// It is not done yet.
    Harness,
    Route,
    Model,
    /// Nobody measured it.
    Unknown,
}

const EVERYONE: [Whose; 5] = [
    Whose::Server,
    Whose::Harness,
    Whose::Route,
    Whose::Model,
    Whose::Unknown,
];

impl Whose {
    fn says(self) -> (String, String) {
        match self {
            Self::Server => (
                tr!("session.degradation.installation.heading"),
                tr!("session.degradation.installation.note"),
            ),
            Self::Harness => (
                tr!("session.degradation.harness.heading"),
                tr!("session.degradation.harness.note"),
            ),
            Self::Route => (
                tr!("session.degradation.routing.heading"),
                tr!("session.degradation.routing.note"),
            ),
            Self::Model => (
                tr!("session.degradation.model.heading"),
                tr!("session.degradation.model.note"),
            ),
            Self::Unknown => (
                tr!("session.degradation.unprobed.heading"),
                tr!("session.degradation.unprobed.note"),
            ),
        }
    }
}

type Lack = (Whose, String);

/// Why no picture goes to the model, when none does. `is_missing`: the engine says that it goes without them.
fn pictures(
    it: &Capabilities,
    route: Option<&Verdict>,
    kind: Option<&str>,
    is_missing: bool,
) -> Option<Lack> {
    let route = route.filter(|it| it.source.as_deref() == Some("routing_pool"));
    // Another model of those that PO can take reads them.
    if route.is_some_and(|it| it.value) || (it.images != Some(false) && !is_missing) {
        return None;
    }
    let source = it.images_source.as_deref();
    let not_asked = || matches!(kind, Some("codex" | "acp"));
    // The model reads them, or nobody asked it: they do not get there.
    if it.images == Some(true) || source == Some("adapter") || (source.is_none() && not_asked()) {
        return Some((Whose::Harness, tr!("session.harness.images_adapter")));
    }
    let measured = matches!(
        source,
        Some("catalog" | "reported" | "configured" | "probed")
    );
    Some(match route.and_then(|it| it.cause.as_deref()) {
        Some("pool_unavailable") => (Whose::Route, tr!("session.routing.images_pool_unavailable")),
        Some("pool_unbuilt") => (
            Whose::Unknown,
            tr!("routing.capabilities.banner.imagesPoolUnbuilt"),
        ),
        _ if !measured => (Whose::Unknown, tr!("session.unprobed.images")),
        Some("pool_lacks_it") => (
            Whose::Model,
            tr!("routing.capabilities.banner.poolLacksImages"),
        ),
        _ => (Whose::Model, tr!("session.model.images")),
    })
}

/// The points where PO plugs what it has to do around a turn: those that run, and those that do not. None: it is all or
/// nothing, and it is said as such.
fn points(it: &Capabilities) -> Option<String> {
    const LOOP: [&str; 3] = ["before_tool", "after_tool", "before_compaction"];
    const REST: [&str; 5] = [
        "session_start",
        "user_prompt_submit",
        "before_stop",
        "before_subagent_stop",
        "notification",
    ];
    let all = it.hooks.as_deref() == Some("in_protocol");
    let runs = |point: &str| match &it.hook_points {
        Some(said) if !LOOP.contains(&point) => said.get(point).copied().unwrap_or(all),
        _ => all,
    };
    let (served, missing): (Vec<_>, Vec<_>) = LOOP.into_iter().chain(REST).partition(|it| runs(it));
    (!served.is_empty() && !missing.is_empty()).then(|| {
        tr!(
            "session.harness.hook_points",
            served = served.join(", "),
            missing = missing.join(", ")
        )
    })
}

/// What an engine says that it goes without, and what it cannot do by what is known of it: whose doing it is comes first.
pub fn lacks(
    said: &[String],
    it: &Capabilities,
    route: Option<&Verdict>,
    kind: Option<&str>,
) -> Vec<Lack> {
    let mut all: Vec<Lack> = Vec::new();
    // An engine that says nothing goes without nothing: what it can do is only read to say whose doing it is.
    if said.is_empty() {
        return all;
    }
    let is_said = |name: &str| said.iter().any(|it| it == name);
    let window = it.context_window.and_then(|it| it.value);
    let is_measured = window.is_some_and(|it| it > 0);
    all.extend(pictures(it, route, kind, is_said("images")));
    // It has it, and it does not get there: that is not the doing of the model.
    let of = |has: Option<bool>, ours: String, its: String| match has {
        Some(true) => (Whose::Harness, ours),
        _ => (Whose::Model, its),
    };
    let unknown = |name: &str| {
        let feature = name.replace(['_', '-'], " ");
        let feature = feature.trim();
        tr!("session.harness.unknown", feature = feature)
    };
    for name in said {
        let one = match name.as_str() {
            "images" | "context_window" => continue,
            "nexus_tools" => (Whose::Server, tr!("session.installation.nexus_tools")),
            "resume_after_restart" => (
                Whose::Server,
                tr!("session.installation.resume_after_restart"),
            ),
            // It says when it is too long, and nobody knows how long that is.
            "compaction" if it.compaction_signal == Some(true) && !is_measured => {
                (Whose::Unknown, tr!("session.unprobed.compaction"))
            }
            "compaction" => of(
                it.compaction_signal,
                tr!("session.harness.compaction"),
                tr!("session.model.compaction"),
            ),
            "tools" => of(
                it.tools,
                tr!("session.harness.tools"),
                tr!("session.model.tools"),
            ),
            "project_orchestrator_tools" => of(
                it.per_session_mcp,
                unknown(name),
                tr!("session.model.project_orchestrator_tools"),
            ),
            "hooks" => (Whose::Harness, tr!("session.harness.hooks")),
            "hooks_fallback" => (Whose::Harness, tr!("session.harness.hooks_fallback")),
            "message_queue" => (Whose::Harness, tr!("session.harness.message_queue")),
            "auto_continue" => (Whose::Harness, tr!("session.harness.auto_continue")),
            "retry" => (Whose::Harness, tr!("session.harness.retry")),
            "nats" => (Whose::Harness, tr!("session.harness.nats")),
            "enrichment" => (Whose::Harness, tr!("session.harness.enrichment")),
            "subagents" => (Whose::Harness, tr!("session.harness.subagents")),
            // One that these screens do not know is said by its name, and never hidden.
            other => (Whose::Harness, unknown(other)),
        };
        all.push(one);
    }
    if it.tools == Some(false) && !is_said("tools") {
        all.push((Whose::Model, tr!("session.model.tools")));
    }
    if !is_measured {
        all.push((Whose::Unknown, tr!("session.unprobed.context_window")));
    }
    all.extend(points(it).map(|it| (Whose::Harness, it)));
    all.sort_by_key(|it| it.0);
    all.dedup();
    all
}

impl Target {
    /// What this conversation goes without. One that has not begun says nothing of it yet.
    fn lacks(self) -> Vec<Lack> {
        let Some(open) = self.open else {
            return Vec::new();
        };
        let runs = self.seen().map(|it| it.runs).unwrap_or_default();
        let said = open.heard.standing.read().lacks.clone();
        let engine = self.engine_id().and_then(|it| self.known.engine(&it));
        let kind = engine.as_ref().map(|it| it.kind.as_str());
        let can = runs.capabilities.unwrap_or_default();
        let route = runs.effective_capabilities.and_then(|it| it.images);
        let mut all = lacks(&said, &can, route.as_ref(), kind);
        // The program of another machine has none of the tools of PO, and nothing says it but that.
        if kind == Some("claude_code_remote") && can.per_session_mcp != Some(true) {
            all.push((Whose::Harness, tr!("front.chat.remoteWithout")));
        }
        if can.interactive_permissions == Some(false) {
            let (says, more) = (
                tr!("providers.capabilities.policyOnly"),
                tr!("providers.capabilities.policyOnlyDetail"),
            );
            all.push((Whose::Model, format!("{says} {more}")));
        }
        all.sort_by_key(|it| it.0);
        all
    }
}

/// A mark next to what the conversation runs on, when it goes without something; and what, once one looks.
#[component]
pub fn Lacks(target: Target) -> impl IntoView {
    let all = Memo::new(move |_| target.lacks());
    let label = Signal::derive(move || {
        let count = all.read().len();
        tr!("session.degradation.collapsedLabel", count = count)
    });
    let of = move |whose: Whose| {
        let all = all.read();
        let mine: Vec<_> = all.iter().filter(|it| it.0 == whose).collect();
        let (title, note) = whose.says();
        (!mine.is_empty()).then(|| {
            let each = mine.into_iter().map(|it| view! { <li>{it.1.clone()}</li> });
            view! {
                <section class="po-lacks"><h4>{title}</h4><p>{note}</p><ul>{each.collect_view()}</ul></section>
            }
        })
    };
    view! {
        <Show when=move || !all.read().is_empty()>
            <Opens label=label class="po-runs po-runs--lacks" width=400.0 face=|| icon(lu::LuInfo)>
                <h3 class="po-lacks-title">{tr!("session.degradation.title")}</h3>
                {move || EVERYONE.map(of).into_iter().flatten().collect_view()}
            </Opens>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use po_contract::engines::Window;

    fn whose(said: &[&str], it: &Capabilities, route: Option<&Verdict>) -> Vec<Whose> {
        let said: Vec<String> = said.iter().map(|it| it.to_string()).collect();
        lacks(&said, it, route, Some("openai_compatible"))
            .into_iter()
            .map(|it| it.0)
            .collect()
    }

    fn measured() -> Capabilities {
        Capabilities {
            context_window: Some(Window { value: Some(8_000) }),
            images: Some(true),
            tools: Some(true),
            ..Capabilities::default()
        }
    }

    #[test]
    fn what_is_missing_says_whose_doing_it_is() {
        let none = Capabilities::default();
        assert_eq!(whose(&[], &none, None), []);
        let all = ["message_queue", "nexus_tools", "tools"];
        assert_eq!(
            whose(&all, &measured(), None),
            [Whose::Server, Whose::Harness, Whose::Harness]
        );
        let without = Capabilities {
            tools: Some(false),
            ..measured()
        };
        assert_eq!(whose(&["tools"], &without, None), [Whose::Model]);
        assert_eq!(
            whose(&["nats"], &without, None),
            [Whose::Harness, Whose::Model]
        );
        // Nobody measured how much it remembers: that is not a model that forgets.
        let window = Capabilities {
            context_window: None,
            compaction_signal: Some(true),
            ..measured()
        };
        assert_eq!(
            whose(&["compaction"], &window, None),
            [Whose::Unknown, Whose::Unknown]
        );
        assert_eq!(
            lacks(&["brand_new".into()], &measured(), None, None).len(),
            1
        );
    }

    #[test]
    fn a_model_that_reads_no_picture_is_not_one_that_nobody_asked() {
        let blind = |source: Option<&str>| Capabilities {
            images: Some(false),
            images_source: source.map(str::to_string),
            ..measured()
        };
        let route = |value: bool, cause: &str| Verdict {
            value,
            source: Some("routing_pool".into()),
            cause: Some(cause.into()),
        };
        let of = |it: &Capabilities, route: Option<&Verdict>| whose(&["images"], it, route);
        assert_eq!(of(&blind(Some("catalog")), None), [Whose::Model]);
        assert_eq!(of(&blind(None), None), [Whose::Unknown]);
        assert_eq!(of(&blind(Some("adapter")), None), [Whose::Harness]);
        // It reads them, and they do not get there.
        assert_eq!(of(&measured(), None), [Whose::Harness]);
        let none = route(false, "pool_unavailable");
        assert_eq!(of(&blind(Some("catalog")), Some(&none)), [Whose::Route]);
        let some = route(true, "");
        assert_eq!(of(&blind(Some("catalog")), Some(&some)), []);
    }

    #[test]
    fn points_are_said_one_by_one_when_some_of_them_run() {
        let of = |hooks: &str, said: &[(&str, bool)]| {
            let said = said.iter().map(|it| (it.0.to_string(), it.1)).collect();
            points(&Capabilities {
                hooks: Some(hooks.into()),
                hook_points: Some(said),
                ..Capabilities::default()
            })
        };
        assert_eq!(of("in_protocol", &[]), None);
        assert_eq!(of("none", &[]), None);
        let some = of("none", &[("session_start", true)]).unwrap();
        assert!(some.contains("session_start") && some.contains("before_tool"));
    }
}
