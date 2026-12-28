//! What every conversation may do without asking, and what it never may; and what whoever is here allowed for good.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::engines::{Lasting, LastingRules, ToolRules};
use uuid::Uuid;

use super::{Mode, Target};
use crate::api;
use crate::reading::{Answer, reading};
use crate::tr;
use crate::ui::{Sheet, icon, use_notices};

const CONFIG: &str = "/api/chat/config";
const LASTING: &str = "/api/chat/permission-rules";

/// Those that one adds the most, in the words of Claude Code.
const OFTEN_ALLOWED: [&str; 7] = [
    "mcp__project-orchestrator__*",
    "Bash(git *)",
    "Bash(cargo *)",
    "Bash(npm *)",
    "Read",
    "Edit",
    "WebSearch",
];
const OFTEN_REFUSED: [&str; 4] = [
    "Bash(rm -rf *)",
    "Bash(sudo *)",
    "Bash(curl *)",
    "Read(.env*)",
];

fn called(pattern: &str) -> String {
    match pattern {
        "mcp__project-orchestrator__*" => tr!("siteChat.permissions.presets.mcpTools"),
        "Bash(git *)" => tr!("siteChat.permissions.presets.git"),
        "Bash(cargo *)" => tr!("siteChat.permissions.presets.cargo"),
        "Bash(npm *)" => tr!("siteChat.permissions.presets.npm"),
        "Read" => tr!("siteChat.permissions.presets.readFiles"),
        "Edit" => tr!("siteChat.permissions.presets.editFiles"),
        "WebSearch" => tr!("siteChat.permissions.presets.webSearch"),
        "Bash(rm -rf *)" => tr!("siteChat.permissions.presets.destructiveRm"),
        "Bash(sudo *)" => tr!("siteChat.permissions.presets.sudo"),
        "Bash(curl *)" => tr!("siteChat.permissions.presets.curl"),
        "Read(.env*)" => tr!("siteChat.permissions.presets.envFiles"),
        other => other.to_string(),
    }
}

impl Mode {
    /// What it lets the tools do, in a sentence.
    fn says(self, is_claude: bool) -> String {
        match (self, is_claude) {
            (Self::Trust, true) => tr!("toolPolicy.settings.claude.trust.description"),
            (Self::AutoEdits, true) => tr!("toolPolicy.settings.claude.auto_edits.description"),
            (Self::Ask, true) => tr!("toolPolicy.settings.claude.ask.description"),
            (Self::PlanOnly, true) => tr!("toolPolicy.settings.claude.plan_only.description"),
            (Self::Trust, false) => tr!("toolPolicy.settings.neutral.trust.description"),
            (Self::AutoEdits, false) => tr!("toolPolicy.settings.neutral.auto_edits.description"),
            (Self::Ask, false) => tr!("toolPolicy.settings.neutral.ask.description"),
            (Self::PlanOnly, false) => tr!("toolPolicy.settings.neutral.plan_only.description"),
        }
    }
}

/// The rules as they are asked for. A mode that nobody touched goes back word for word: that of Claude Code alone
/// (`dontAsk`) is not the one that it is shown as.
fn asked(kept: &ToolRules, mode: Mode, is_claude: bool, may: [Vec<String>; 2]) -> ToolRules {
    let [allowed_tools, disallowed_tools] = may;
    ToolRules {
        mode: match Mode::read(&kept.mode) == mode {
            true => kept.mode.clone(),
            false => mode.wire(is_claude).to_string(),
        },
        allowed_tools,
        disallowed_tools,
    }
}

#[component]
pub fn Settings(target: Target, open: RwSignal<bool>) -> impl IntoView {
    let notices = use_notices();
    let read = reading(|| api::get::<ToolRules>(CONFIG));
    let is_claude = untrack(move || target.is_claude());
    // The rules are in the words of Claude Code: one that reads none would let somebody write them, and do nothing of them.
    let reads_rules = is_claude || untrack(move || target.reads_rules());
    let mode = RwSignal::new(Mode::Ask);
    let (allowed, refused) = (RwSignal::new(Vec::new()), RwSignal::new(Vec::new()));
    let kept = RwSignal::new(None::<ToolRules>);
    Effect::new(move |_| {
        // Once: what one changed is not lost because it is read again.
        if let Some(rules) = read.ready().filter(|_| kept.read_untracked().is_none()) {
            mode.set(Mode::read(&rules.mode));
            allowed.set(rules.allowed_tools.clone());
            refused.set(rules.disallowed_tools.clone());
            kept.set(Some(rules));
        }
    });
    let next = Memo::new(move |_| {
        let may = [allowed.get(), refused.get()];
        Some(asked(kept.read().as_ref()?, mode.get(), is_claude, may))
    });
    let changed = Memo::new(move |_| *next.read() != *kept.read());
    let busy = RwSignal::new(false);
    let saves = move |_| {
        let Some(with) = next.get_untracked().filter(|_| !busy.get_untracked()) else {
            return;
        };
        busy.set(true);
        leptos::task::spawn_local(async move {
            let answer = api::change(Method::PATCH, CONFIG, Some(&with)).await;
            // What a conversation that begins may do is that, from now on.
            if answer.is_ok() {
                target.known.rule.again();
            }
            match answer {
                Ok(()) => {
                    notices.done(tr!("siteChat.permissions.saved"));
                    open.try_set(false);
                }
                Err(why) => {
                    notices.failed(why.said());
                    busy.try_set(false);
                }
            }
        });
    };
    let close = Callback::new(move |()| open.set(false));
    let never_trusted = untrack(move || target.is_never_trusted());
    let one = move |it: Mode| {
        let is_refused = it == Mode::Trust && never_trusted;
        let says = match is_refused {
            true => tr!("toolPolicy.trustRequiresSandbox"),
            false => it.says(is_claude),
        };
        view! {
            <label class="po-choice">
                <input type="radio" name="po-permission-mode" disabled=is_refused prop:checked=move || mode.get() == it on:change=move |_| mode.set(it) />
                <span><b><i class=it.class()></i>{it.name(is_claude)}</b><span>{says}</span></span>
            </label>
        }
    };
    let rules = move || {
        match reads_rules {
        true => view! {
            <Patterns title=tr!("siteChat.permissions.allowedLabel") says=tr!("siteChat.permissions.allowedDescription") all=allowed often=&OFTEN_ALLOWED />
            <Patterns title=tr!("siteChat.permissions.disallowedLabel") says=tr!("siteChat.permissions.disallowedDescription") all=refused often=&OFTEN_REFUSED />
        }
        .into_any(),
        false => view! {
            <section class="po-rules"><h3>{tr!("siteChat.permissions.toolRules")}</h3><p>{tr!("toolPolicy.rulesUnsupported")}</p></section>
        }
        .into_any(),
    }
    };
    let body = move || {
        if kept.read().is_some() {
            return view! {
                <fieldset class="po-choices po-modes"><legend>{tr!("siteChat.permissions.modeTitle")}</legend>{Mode::ALL.map(one).collect_view()}</fieldset>
                {rules()}
            }
            .into_any();
        }
        match read.get() {
            Answer::Failed(why) => view! { <p class="vw-champ-erreur" role="alert">{tr!("siteChat.permissions.loadFailed")}" "{why.said()}</p> }.into_any(),
            _ => view! { <p role="status">{tr!("ui.loading")}</p> }.into_any(),
        }
    };
    view! {
        <Sheet title=tr!("siteChat.permissions.title") on_close=close actions=move || view! {
            <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| close.run(())>{tr!("siteChat.permissions.cancel")}</button>
            <button type="button" class="vw-bouton vw-bouton--primaire" disabled=move || busy.get() || !changed.get() on:click=saves>
                {move || match busy.get() {
                    true => tr!("siteChat.permissions.saving"),
                    false => tr!("siteChat.permissions.save"),
                }}
            </button>
        }>
            <div class="po-form">{body}<ForGood /></div>
        </Sheet>
    }
}

/// The calls that are always allowed, or never, by what they look like.
#[component]
fn Patterns(
    title: String,
    says: String,
    all: RwSignal<Vec<String>>,
    often: &'static [&'static str],
) -> impl IntoView {
    let written = RwSignal::new(String::new());
    let adds = move |pattern: &str| {
        let pattern = pattern.trim().to_string();
        if !pattern.is_empty() && !all.read_untracked().contains(&pattern) {
            all.update(|all| all.push(pattern));
        }
    };
    let adds_written = move || {
        adds(&written.get_untracked());
        written.set(String::new());
    };
    let enters = move |event: web_sys::KeyboardEvent| {
        if event.key() == "Enter" && !event.is_composing() {
            event.prevent_default();
            adds_written();
        }
    };
    let one = move |pattern: String| {
        let label = tr!("siteChat.permissions.chipRemoveAria", value = pattern);
        let it = pattern.clone();
        view! {
            <li><code dir="ltr">{pattern}</code>
                <button type="button" aria-label=label title=tr!("siteChat.permissions.chipRemove")
                    on:click=move |_| all.update(|all| all.retain(|known| *known != it))>{icon(lu::LuX)}</button></li>
        }
    };
    let proposed = move || {
        let known = all.read();
        let rest = often
            .iter()
            .filter(|it| !known.iter().any(|known| known == *it));
        let one = |it: &&'static str| {
            let it = *it;
            view! { <button type="button" class="po-chip" title=it on:click=move |_| adds(it)>{icon(lu::LuPlus)}{called(it)}</button> }
        };
        rest.map(one).collect_view()
    };
    let label = title.clone();
    view! {
        <section class="po-rules" role="group" aria-label=label>
            <h3>{title}</h3><p>{says}</p>
            <ul class="po-patterns"><For each=move || all.get() key=String::clone let(it)>{one(it)}</For></ul>
            <div class="po-pattern">
                <input class="vw-champ-saisie" type="text" dir="ltr" autocomplete="off" autocapitalize="off" spellcheck="false"
                    placeholder=tr!("siteChat.permissions.patternPlaceholder") aria-label=tr!("siteChat.permissions.patternPlaceholder")
                    prop:value=written on:input=move |event| written.set(event_target_value(&event)) on:keydown=enters />
                <button type="button" class="vw-bouton" disabled=move || written.read().trim().is_empty() on:click=move |_| adds_written()>
                    {tr!("siteChat.permissions.add")}</button>
            </div>
            <div class="po-often">{proposed}</div>
        </section>
    }
}

/// What whoever is here allowed for good, one call after the other: each can be taken back, and is asked again at once.
#[component]
fn ForGood() -> impl IntoView {
    let notices = use_notices();
    let read = reading(|| api::get::<LastingRules>(LASTING));
    let goes = RwSignal::new(None::<Uuid>);
    let revokes = move |id: Uuid| {
        if goes.get_untracked().is_some() {
            return;
        }
        goes.set(Some(id));
        leptos::task::spawn_local(async move {
            let done = api::change(Method::DELETE, &format!("{LASTING}/{id}"), None::<&()>).await;
            if goes.try_set(None).is_some() {
                return;
            }
            match done {
                Ok(()) => {
                    read.amend(|it| it.rules.retain(|it| it.id != id));
                    notices.done(tr!("chatA-tools.lastingRules.revoked"));
                }
                Err(_) => notices.failed(tr!("chatA-tools.lastingRules.revokeFailed")),
            }
        });
    };
    let one = move |it: Lasting| {
        let engine = match it.engine.as_str() {
            "native" => tr!("chatA-tools.lastingRules.engineNative"),
            "claude_code" => tr!("chatA-tools.lastingRules.engineClaudeCode"),
            other => other.to_string(),
        };
        let label = format!("{} : {}", tr!("chatA-tools.lastingRules.revoke"), it.rule);
        view! {
            <li class:po-lasting--off=!it.holds>
                <code dir="ltr" title=it.rule.clone()>{it.rule.clone()}</code>
                <p><bdi title=it.root>{it.project}</bdi>" · "{engine}
                    {it.sandbox_disabled.then(|| view! { " · "<b>{tr!("chatA-tools.lastingRules.sandboxDisabled")}</b> })}
                    {(!it.holds).then(|| view! { " · "<em>{tr!("chatA-tools.lastingRules.notHeld")}</em> })}</p>
                <button type="button" class="vw-bouton vw-bouton--petit" aria-label=label disabled=move || goes.read().is_some()
                    on:click=move |_| revokes(it.id)>{tr!("chatA-tools.lastingRules.revoke")}</button>
            </li>
        }
    };
    let body = move || {
        match read.get() {
        Answer::Waiting => view! { <p role="status">{tr!("ui.loading")}</p> }.into_any(),
        Answer::Failed(_) => {
            view! { <p class="vw-champ-erreur" role="alert">{tr!("chatA-tools.lastingRules.loadFailed")}</p> }.into_any()
        }
        Answer::Ready(it) if !it.enabled => {
            view! { <p>{tr!("chatA-tools.lastingRules.disabled")}</p> }.into_any()
        }
        Answer::Ready(it) if it.rules.is_empty() => {
            view! { <p>{tr!("chatA-tools.lastingRules.empty")}</p> }.into_any()
        }
        Answer::Ready(it) => {
            let all = it.rules.into_iter().map(one).collect_view();
            view! { <ul class="po-lasting">{all}</ul> }.into_any()
        }
    }
    };
    view! {
        <section class="po-rules">
            <h3>{tr!("chatA-tools.lastingRules.title")}</h3><p>{tr!("chatA-tools.lastingRules.description")}</p>
            {body}
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mode_that_nobody_touched_goes_back_as_it_came() {
        let kept = ToolRules {
            mode: "dontAsk".into(),
            allowed_tools: vec!["Read".into()],
            disallowed_tools: vec![],
        };
        let shown = Mode::read(&kept.mode);
        let may = || [vec!["Read".to_string(), "Edit".into()], vec![]];
        let same = asked(&kept, shown, true, may());
        assert_eq!(
            (same.mode.as_str(), same.allowed_tools.len()),
            ("dontAsk", 2)
        );
        assert_eq!(asked(&kept, Mode::PlanOnly, true, may()).mode, "plan");
        assert_eq!(asked(&kept, Mode::PlanOnly, false, may()).mode, "plan_only");
    }
}
