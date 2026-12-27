//! A call that waits for somebody to allow it: what it would do, all of it, and what is given when it is allowed.

use std::collections::BTreeMap;

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{Consent, Permit};
use serde_json::Value;

use super::heard::Heard;
use super::tool::{self, Tool, tool_of};
use super::{at, call as named};
use crate::api::{self, encoded};
use crate::talk::transcript::{Call, Permission, Stands, Went};
use crate::tr;
use crate::ui::{Tone, icon};

#[component]
pub fn Permits(it: Memo<Option<Permission>>, heard: Heard, mirror: Memo<bool>) -> impl IntoView {
    let (busy, wrong) = (RwSignal::new(false), RwSignal::new(None::<String>));
    let request = it.with_untracked(|it| it.as_ref().map(|it| it.id.clone()).unwrap_or_default());
    let request = StoredValue::new(request);
    let answers = move |allow: bool, scope: &'static str| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        wrong.set(None);
        let at = format!(
            "{}/permissions/{}",
            at(heard.id),
            encoded(&request.read_value())
        );
        leptos::task::spawn_local(async move {
            let with = Permit { allow, scope };
            // What was decided comes with the conversation: the buttons go when it is there.
            if let Err(why) = api::change(Method::POST, &at, Some(&with)).await {
                wrong.try_set(Some(why.said()));
                busy.try_set(false);
            }
        });
    };
    // What is asked for, as a call that did not begin: it is drawn as any other.
    let call = |it: &Permission| Call {
        tool: it.tool.clone(),
        input: it.input.clone(),
        category: it.category.clone(),
        went: Went::Asked,
        ..Call::default()
    };
    let is_open = Memo::new(move |_| {
        let it = it.read();
        it.as_ref().is_some_and(|it| it.stands == Stands::Open) && !mirror.get()
    });
    let always = Memo::new(move |_| it.read().as_ref().is_some_and(|it| it.always));
    let asks = move || {
        let call = call(it.get().as_ref()?);
        let tool = tool_of(&call);
        // Whoever allows it has to know exactly which file: all of its path, and not its end.
        // One that is changed says it above what changes in it.
        let is_a_change = matches!(tool, Tool::Edit | Tool::Write | Tool::Patch);
        let path = named::path(&call.input).filter(|_| !is_a_change);
        let path = path.map(str::to_string);
        // What is asked is about a place, or about this call.
        let place = it.read().as_ref().and_then(|it| it.consent.clone());
        let asks = match place {
            Some(it) => view! {
                <b>{tr!("chatA-tools.permission.originQuestion")}" "<code dir="ltr">{it.subject}</code></b>
            }
            .into_any(),
            None => view! { <b>{tr!("front.chat.permission")}</b> }.into_any(),
        };
        Some(view! {
            <p class="po-asks-head">{icon(lu::LuShieldQuestion)}{asks}</p>
            <p class="po-asks-what"><span class=tool.class()>{icon(tool.icon())}</span><b>{tool.name(&call)}</b>
                {(!is_a_change).then(|| view! { <span class="po-asks-gist">{tool.gist(&call)}</span> })}</p>
            {path.map(|it| view! { <p class="po-asks-path" dir="ltr">{it}</p> })}
            {asked_with(&tool, &call)}
        })
    };
    // Once it is answered, it is a line among others.
    let was = move || {
        let it = it.get()?;
        let call = call(&it);
        let tool = tool_of(&call);
        // What is given for longer than this time is said.
        let rule = it
            .rule
            .clone()
            .filter(|_| matches!(&it.stands, Stands::Allowed(Some(scope)) if scope != "once"));
        let (tone, says) = match &it.stands {
            Stands::Open => (Tone::Warning, tr!("front.chat.permission")),
            Stands::Allowed(scope) => {
                let says = match scope.as_deref() {
                    Some("session") => tr!("chatA-tools.permission.allowedSession"),
                    Some("always") => tr!("chatA-tools.permission.allowedAlways"),
                    _ => tr!("chatA-tools.permission.allowed"),
                };
                (Tone::Success, says)
            }
            Stands::Denied => (Tone::Danger, tr!("chatA-tools.permission.denied")),
            Stands::Expired => (Tone::Neutral, tr!("front.chat.expired")),
        };
        Some(view! {
            <p class="po-permitted">
                <i class="po-rail po-rail--asked"></i><span class=tool.class()>{icon(tool.icon())}</span>
                <span class="po-call-gist" dir="auto">{tool.gist(&call)}</span>
                <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{says}</span>
                {rule.map(|it| view! { <code class="po-rule" dir="ltr" title=it.clone()>{it.clone()}</code> })}
            </p>
        })
    };
    let answers = move || {
        view! {
            <div class="po-asks po-asks--open">
                {asks}
                <div class="po-asks-answers" role="group" aria-label=tr!("chatA-tools.permission.actions")>
                    <button type="button" class="vw-bouton vw-bouton--primaire" disabled=busy on:click=move |_| answers(true, "once")>
                        {tr!("chatA-tools.permission.allowOnce")}
                    </button>
                    <button type="button" class="vw-bouton" disabled=busy title=tr!("chatA-tools.permission.sessionHint")
                        on:click=move |_| answers(true, "session")>{tr!("chatA-tools.permission.allowSession")}</button>
                    <Show when=move || always.get()>
                        <button type="button" class="vw-bouton" disabled=busy title=tr!("chatA-tools.permission.alwaysHint")
                            on:click=move |_| answers(true, "always")>{tr!("chatA-tools.permission.allowAlways")}</button>
                    </Show>
                    <button type="button" class="vw-bouton vw-bouton--fantome" disabled=busy on:click=move |_| answers(false, "once")>
                        {tr!("chatA-tools.permission.deny")}
                    </button>
                </div>
                {move || it.get().map(|it| covers(&it))}
                {move || wrong.get().map(|why| view! { <p class="vw-champ-erreur" role="alert">{why}</p> })}
            </div>
        }
    };
    view! { <Show when=move || is_open.get() fallback=move || was>{answers()}</Show> }
}

/// All that a call would do. What its drawing does not say is written under it: a place that is left, every place at once.
fn asked_with(tool: &Tool, call: &Call) -> AnyView {
    match tool {
        // The terminal says the rest itself.
        Tool::Shell => tool.whole(call),
        Tool::Edit | Tool::Write => {
            let rest = named::rest(&call.input, &[]);
            view! {
                {tool.whole(call)}
                {(!rest.is_empty()).then(|| view! { <tool::Text said=rest kind="json" /> })}
            }
            .into_any()
        }
        Tool::Patch => tool.whole(call),
        _ => {
            let whole = named::whole(&call.input);
            (!whole.is_empty())
                .then(|| view! { <tool::Text said=whole kind="json" /> })
                .into_any()
        }
    }
}

/// What is given with each answer, before one gives it: a place, or this call and no other.
fn covers(it: &Permission) -> AnyView {
    if let Some(Consent { destinations, .. }) = &it.consent {
        let places = destinations.iter().cloned();
        let places = places.map(|it| view! { <li><code dir="ltr">{it}</code></li> });
        let always = it.always.then(|| {
            view! {
                <li>{tr!("chatA-tools.permission.originAlways")}<ul>{places.collect_view()}</ul>
                    {tr!("chatA-tools.permission.originAlwaysRevocable")}</li>
            }
        });
        return view! {
            <ul class="po-covers">
                <li>{tr!("chatA-tools.permission.originOnce")}</li>
                <li>{tr!("chatA-tools.permission.originSession")}</li>
                {always}
            </ul>
        }
        .into_any();
    }
    let line = |says: String, what: String| {
        view! { <p class="po-covers">{says}<code dir="ltr" title=what.clone()>{what.clone()}</code></p> }
    };
    // The server is the one who says what an answer about a place covers: this only says which place the call reaches.
    if let Some(place) = place_of(it) {
        let always = it.always.then(|| {
            view! { <p class="po-covers">{tr!("chatA-tools.permission.destinationAlwaysCovers")}</p> }
        });
        return view! { {line(tr!("chatA-tools.permission.destinationCovers"), place)}{always} }
            .into_any();
    }
    let rule = rule_of(&it.tool, &it.input);
    let always = it
        .always
        .then(|| line(tr!("chatA-tools.permission.alwaysCovers"), rule.clone()));
    view! { {line(tr!("chatA-tools.permission.sessionCovers"), rule.clone())}{always} }.into_any()
}

/// `https://example.com`, for a call that goes there.
fn place_of(it: &Permission) -> Option<String> {
    let url = it.input.get("url").and_then(Value::as_str)?;
    if it.category.as_deref() != Some("web") {
        return None;
    }
    let (scheme, rest) = url.trim().split_once("://")?;
    let host = rest.split(['/', '?', '#']).next()?;
    // Who one says one is there is not the place.
    let host = host.rsplit('@').next().filter(|it| !it.is_empty())?;
    Some(format!("{scheme}://{host}").to_lowercase())
}

/// A call as the server compares it with those that were allowed, in the words that it says afterwards
/// (`permission_decision.rule`): two calls that differ never read the same.
fn rule_of(tool: &str, input: &Value) -> String {
    let command = input.get("command").and_then(Value::as_str);
    let Some(command) = command else {
        return format!("{tool} {}", in_order(input));
    };
    let fields = input.as_object().into_iter().flatten();
    let fields = fields.filter(|(name, _)| !matches!(name.as_str(), "command" | "description"));
    let fields: BTreeMap<_, _> = fields.collect();
    let rest = fields.into_iter();
    let rest = rest.map(|(name, it)| format!("{}={}", Value::from(name.as_str()), in_order(it)));
    let rest: Vec<String> = rest.collect();
    let command = command.trim();
    match rest.is_empty() {
        true => format!("{tool}: {command}"),
        false => format!("{tool}: {command} [{}]", rest.join(", ")),
    }
}

/// Its JSON, the names in their order: two ways to write the same thing are one.
fn in_order(value: &Value) -> String {
    match value {
        Value::Object(all) => {
            let all: BTreeMap<_, _> = all.iter().collect();
            let all = all.into_iter();
            let all =
                all.map(|(name, it)| format!("{}:{}", Value::from(name.as_str()), in_order(it)));
            format!("{{{}}}", all.collect::<Vec<_>>().join(","))
        }
        Value::Array(all) => {
            let all: Vec<String> = all.iter().map(in_order).collect();
            format!("[{}]", all.join(","))
        }
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn what_is_allowed_for_longer_is_said_as_the_server_says_it() {
        // The words of `chat::session_grants` for the same calls.
        let input = json!({"timeout": 5000, "command": " ls -la ", "description": "Lister", "dangerouslyDisableSandbox": true});
        assert_eq!(
            rule_of("Bash", &input),
            "Bash: ls -la [\"dangerouslyDisableSandbox\"=true, \"timeout\"=5000]"
        );
        assert_eq!(rule_of("Bash", &json!({"command": "ls"})), "Bash: ls");
        assert_eq!(
            rule_of(
                "Edit",
                &json!({"old_string": "a\n", "file_path": "b", "in": {"z": 1, "a": [2]}})
            ),
            r#"Edit {"file_path":"b","in":{"a":[2],"z":1},"old_string":"a\n"}"#
        );
    }

    #[test]
    fn the_place_of_a_call_is_all_but_the_page_and_the_name_that_one_gives() {
        let of = |url: &str, category: &str| {
            place_of(&Permission {
                id: "p".into(),
                tool: "WebFetch".into(),
                input: json!({"url": url}),
                category: Some(category.into()),
                always: false,
                consent: None,
                rule: None,
                stands: Stands::Open,
            })
        };
        let is = |it: &str| Some(it.to_string());
        assert_eq!(of("https://A.b:8080/c?d", "web"), is("https://a.b:8080"));
        assert_eq!(
            of("http://safe.com@evil.com/", "web"),
            is("http://evil.com")
        );
        assert_eq!(of("https://a.b", "command"), None);
        assert_eq!(of("a.b", "web"), None);
    }
}
