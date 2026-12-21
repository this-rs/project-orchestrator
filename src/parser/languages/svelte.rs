//! Svelte 5 component extractor.
//!
//! A `.svelte` file is parsed in two layers, the way editors do it:
//!
//! 1. The Svelte grammar (`crates/tree-sitter-svelte`) parses the component
//!    STRUCTURE: scripts, elements, components, attributes, blocks and tags.
//!    Script bodies and `{…}` expressions are opaque leaves in that tree.
//! 2. Those leaves are parsed by the TypeScript grammar through tree-sitter
//!    injection ([`tree_sitter::Parser::set_included_ranges`]) over the WHOLE
//!    file text, so every node keeps its original-file position: line numbers
//!    need no correction, and nothing is sliced or masked.
//!
//! What lands in [`ParsedFile`]:
//! - the symbols and imports of `<script>` and `<script module>`, through the
//!   TypeScript extractor;
//! - the component itself as a [`FunctionNode`] named like Svelte names it
//!   (`EventForm.svelte` → `EventForm`, `+page.svelte` → `_page`): a Svelte 5
//!   component compiles to a function, its props are its parameters, and the
//!   graph only draws `CALLS` between functions;
//! - each `{#snippet name(params)}` as a [`FunctionNode`];
//! - as function calls of the component (or of the enclosing snippet): calls in
//!   the script's top-level code (`$effect(() => load())`), in markup
//!   expressions, `<Child/>` usages, `{@render s()}`, event handlers given by
//!   name (`onclick={save}`), `{@attach f}` and `use:`/`transition:`/`in:`/
//!   `out:`/`animate:` directives.
//!
//! Runes (`$state`, `$derived.by`, `$props`, …) are compiler syntax, not calls,
//! and are never recorded as such.

use crate::neo4j::models::*;
use crate::parser::helpers::*;
use crate::parser::{FunctionCall, ParsedFile};
use anyhow::{Context, Result};
use std::collections::HashMap;
use tree_sitter::{Node, Parser, Point, Range, Tree};

/// Extract a Svelte component.
///
/// `root` is the Svelte-grammar tree of `source`; `ts` is a parser already set
/// to the TypeScript grammar, used for injection. Its included ranges are reset
/// before returning, whatever happens.
pub fn extract(
    root: &Node,
    source: &str,
    file_path: &str,
    ts: &mut Parser,
    parsed: &mut ParsedFile,
) -> Result<()> {
    let result = extract_inner(root, source, file_path, ts, parsed);
    // An empty slice means "the whole document" again.
    let _ = ts.set_included_ranges(&[]);
    result
}

fn extract_inner(
    root: &Node,
    source: &str,
    file_path: &str,
    ts: &mut Parser,
    parsed: &mut ParsedFile,
) -> Result<()> {
    let name = component_name(file_path);
    let line_end = root.end_position().row as u32 + 1;
    let component_id = format!("{}:{}:{}", file_path, name, 1);

    let mut component = FunctionNode {
        name: name.clone(),
        visibility: Visibility::Public,
        params: Vec::new(),
        return_type: None,
        generics: Vec::new(),
        is_async: false,
        is_unsafe: false,
        complexity: 1,
        file_path: file_path.to_string(),
        line_start: 1,
        line_end: line_end.max(1),
        docstring: component_doc(root, source),
        owner: None,
    };

    // ── Scripts: one TypeScript program over every <script> body ───────────
    let mut script_ranges = Vec::new();
    for script in children_of_kind(root, "script_element") {
        if let Some(generics) = start_tag_attribute(&script, source, "generics") {
            component
                .generics
                .extend(split_top_level(&generics).into_iter().map(|g| {
                    // `T extends (a: A) => B` → `T`
                    g.split(|c: char| c.is_whitespace() || c == '=' || c == ':')
                        .next()
                        .unwrap_or_default()
                        .to_string()
                }));
        }
        if let Some(body) = children_of_kind(&script, "raw_text").into_iter().next() {
            if body.end_byte() > body.start_byte() {
                script_ranges.push(body.range());
            }
        }
    }

    if !script_ranges.is_empty() {
        let tree = parse_ranges(ts, source, &script_ranges)?;
        let program = tree.root_node();
        super::typescript::extract(&program, source, file_path, parsed)?;
        component.params = extract_props(&program, source);
        collect_component_body_calls(&program, source, &component_id, &mut parsed.function_calls);
    }

    // ── Markup ──────────────────────────────────────────────────────────────
    let mut markup = Markup {
        source,
        file_path,
        own_name: &name,
        ts,
        complexity: 1,
        snippets: Vec::new(),
        calls: Vec::new(),
        handlers: Vec::new(),
    };
    markup.walk(root, &component_id)?;
    component.complexity = markup.complexity;
    let Markup {
        snippets,
        mut calls,
        handlers,
        ..
    } = markup;

    // A value handed to an attribute that is not certainly an event handler
    // (`onpick={choose}` on a component) is a call only when it names a
    // function: one of the component's, a snippet, or an import. `online={x}`
    // or `once={flag}` hand a plain value over.
    let functions: std::collections::HashSet<&str> = parsed
        .functions
        .iter()
        .map(|f| f.name.as_str())
        .chain(snippets.iter().map(|f| f.name.as_str()))
        .chain(
            parsed
                .imports
                .iter()
                .flat_map(|i| i.items.iter().map(String::as_str).chain(i.alias.as_deref())),
        )
        .collect();
    calls.extend(
        handlers
            .into_iter()
            .filter(|h| h.certain || functions.contains(h.call.callee_name.as_str()))
            .map(|h| h.call),
    );

    parsed.symbols.push(name);
    parsed.functions.push(component);
    for snippet in snippets {
        parsed.symbols.push(snippet.name.clone());
        parsed.functions.push(snippet);
    }
    parsed.function_calls.extend(calls);
    Ok(())
}

// ============================================================================
// Component name and documentation
// ============================================================================

/// The name Svelte gives the component of `file_path`.
///
/// Mirrors the compiler's `get_component_name` + identifier sanitising: the
/// file stem (the parent directory for `index`, unless it is `src`), first
/// character upper-cased, every character that cannot appear in an identifier
/// replaced by `_` — so SvelteKit's `+page.svelte` is `_page`.
pub fn component_name(file_path: &str) -> String {
    let path = std::path::Path::new(file_path);
    let mut stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Component")
        .to_string();
    if stem == "index" {
        if let Some(dir) = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .filter(|d| *d != "src")
        {
            stem = dir.to_string();
        }
    }
    let mut chars = stem.chars();
    let capitalised: String = match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => "Component".to_string(),
    };
    let mut name: String = capitalised
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c == '$' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if name.starts_with(|c: char| c.is_ascii_digit()) {
        name.insert(0, '_');
    }
    name
}

/// The `<!-- @component … -->` comment, Svelte's documentation for a component.
fn component_doc(root: &Node, source: &str) -> Option<String> {
    for comment in children_of_kind(root, "comment") {
        let text = get_text(&comment, source)?;
        let body = text
            .trim()
            .trim_start_matches("<!--")
            .trim_end_matches("-->")
            .trim();
        if let Some(doc) = body.strip_prefix("@component") {
            let doc = doc.trim();
            if !doc.is_empty() {
                return Some(doc.to_string());
            }
        }
    }
    None
}

// ============================================================================
// Script: props and top-level calls
// ============================================================================

/// The props declared by `let { … }: Props = $props()`, with their types when
/// the annotation is an inline object type or an interface / object type alias
/// declared in the component's scripts.
fn extract_props(program: &Node, source: &str) -> Vec<Parameter> {
    let Some(declarator) = find_props_declarator(program, source) else {
        return Vec::new();
    };
    let types = declarator
        .child_by_field_name("type")
        .map(|annotation| prop_types(&annotation, program, source))
        .unwrap_or_default();

    let Some(pattern) = declarator.child_by_field_name("name") else {
        return Vec::new();
    };
    if pattern.kind() == "identifier" {
        // `let props: Props = $props()`
        return vec![Parameter {
            name: get_text(&pattern, source).unwrap_or_default().to_string(),
            type_name: declarator
                .child_by_field_name("type")
                .and_then(|t| get_text(&t, source))
                .map(|t| t.trim_start_matches(':').trim().to_string()),
        }];
    }

    let mut params = Vec::new();
    for entry in pattern.named_children(&mut pattern.walk()) {
        let name = match entry.kind() {
            "shorthand_property_identifier_pattern" => get_text(&entry, source).map(str::to_string),
            "object_assignment_pattern" => entry
                .child_by_field_name("left")
                .and_then(|l| get_text(&l, source))
                .map(str::to_string),
            "pair_pattern" => entry
                .child_by_field_name("key")
                .and_then(|k| get_text(&k, source))
                .map(|k| k.trim_matches(|c| c == '\'' || c == '"').to_string()),
            "rest_pattern" => get_text(&entry, source).map(str::to_string),
            _ => None,
        };
        if let Some(name) = name {
            let type_name = types.get(name.as_str()).cloned();
            params.push(Parameter { name, type_name });
        }
    }
    params
}

fn find_props_declarator<'t>(node: &Node<'t>, source: &str) -> Option<Node<'t>> {
    if node.kind() == "variable_declarator" {
        if let Some(value) = node.child_by_field_name("value") {
            if value.kind() == "call_expression"
                && value
                    .child_by_field_name("function")
                    .and_then(|f| get_text(&f, source))
                    == Some("$props")
            {
                return Some(*node);
            }
        }
    }
    for child in node.named_children(&mut node.walk()) {
        if let Some(found) = find_props_declarator(&child, source) {
            return Some(found);
        }
    }
    None
}

/// Prop name → type text, read from the `$props()` annotation.
fn prop_types(annotation: &Node, program: &Node, source: &str) -> HashMap<String, String> {
    let Some(ty) = annotation.named_child(0) else {
        return HashMap::new();
    };
    match ty.kind() {
        "object_type" => members_of(&ty, source),
        "type_identifier" | "generic_type" => {
            let name = if ty.kind() == "generic_type" {
                ty.child_by_field_name("name")
                    .and_then(|n| get_text(&n, source))
            } else {
                get_text(&ty, source)
            };
            name.and_then(|n| find_object_type(program, source, n))
                .map(|body| members_of(&body, source))
                .unwrap_or_default()
        }
        _ => HashMap::new(),
    }
}

/// The body of `interface Name {…}` or `type Name = {…}` declared in `node`.
fn find_object_type<'t>(node: &Node<'t>, source: &str, name: &str) -> Option<Node<'t>> {
    match node.kind() {
        "interface_declaration" | "type_alias_declaration"
            if node
                .child_by_field_name("name")
                .and_then(|n| get_text(&n, source))
                == Some(name) =>
        {
            let body = if node.kind() == "interface_declaration" {
                node.child_by_field_name("body")
            } else {
                node.child_by_field_name("value")
            };
            return body.filter(|b| matches!(b.kind(), "object_type" | "interface_body"));
        }
        _ => {}
    }
    for child in node.named_children(&mut node.walk()) {
        if let Some(found) = find_object_type(&child, source, name) {
            return Some(found);
        }
    }
    None
}

fn members_of(body: &Node, source: &str) -> HashMap<String, String> {
    let mut members = HashMap::new();
    for member in body.named_children(&mut body.walk()) {
        if member.kind() != "property_signature" {
            continue;
        }
        let (Some(name), Some(ty)) = (
            member
                .child_by_field_name("name")
                .and_then(|n| get_text(&n, source)),
            member
                .child_by_field_name("type")
                .and_then(|t| get_text(&t, source)),
        ) else {
            continue;
        };
        members.insert(
            name.trim_matches(|c| c == '\'' || c == '"').to_string(),
            ty.trim_start_matches(':').trim().to_string(),
        );
    }
    members
}

/// Calls made by the component's own top-level code — not those inside the
/// functions and classes the TypeScript extractor records on their own.
fn collect_component_body_calls(
    node: &Node,
    source: &str,
    caller_id: &str,
    out: &mut Vec<FunctionCall>,
) {
    match node.kind() {
        "function_declaration"
        | "generator_function_declaration"
        | "class_declaration"
        | "import_statement" => return,
        "variable_declarator" => {
            // `const save = () => …` is a function of its own.
            if let Some(value) = node.child_by_field_name("value") {
                if matches!(
                    value.kind(),
                    "arrow_function" | "function_expression" | "function"
                ) {
                    return;
                }
            }
        }
        "call_expression" => {
            if let Some(callee) = callee_name(node, source) {
                out.push(call(caller_id, callee, node));
            }
        }
        _ => {}
    }
    for child in node.named_children(&mut node.walk()) {
        collect_component_body_calls(&child, source, caller_id, out);
    }
}

/// Every call inside `node`, attributed to `caller_id`.
fn collect_all_calls(node: &Node, source: &str, caller_id: &str, out: &mut Vec<FunctionCall>) {
    if node.kind() == "call_expression" {
        if let Some(callee) = callee_name(node, source) {
            out.push(call(caller_id, callee, node));
        }
    }
    for child in node.named_children(&mut node.walk()) {
        collect_all_calls(&child, source, caller_id, out);
    }
}

/// The name a `call_expression` calls, or `None` for a rune, a built-in, or a
/// callee that is not a name (`(a || b)()`).
fn callee_name(call: &Node, source: &str) -> Option<String> {
    let function = call.child_by_field_name("function")?;
    referenced_name(&function, source)
}

/// `save` for `save`, `save` for `handlers.save`; `None` for runes (`$state`,
/// `$derived.by`), store reads (`$page`), built-ins and anything else.
fn referenced_name(node: &Node, source: &str) -> Option<String> {
    let text = get_text(node, source)?;
    if text.starts_with('$') {
        return None;
    }
    let name = match node.kind() {
        "identifier" => text.to_string(),
        "member_expression" => node
            .child_by_field_name("property")
            .and_then(|p| get_text(&p, source))?
            .to_string(),
        _ => return None,
    };
    if crate::parser::noise_filter::is_builtin_call(&name) {
        return None;
    }
    Some(name)
}

fn call(caller_id: &str, callee_name: String, at: &Node) -> FunctionCall {
    FunctionCall {
        caller_id: caller_id.to_string(),
        callee_name,
        line: at.start_position().row as u32 + 1,
        confidence: 0.50,
        reason: "unscored".to_string(),
    }
}

// ============================================================================
// Markup
// ============================================================================

struct Markup<'s, 'p> {
    source: &'s str,
    file_path: &'s str,
    own_name: &'s str,
    ts: &'p mut Parser,
    complexity: u32,
    snippets: Vec<FunctionNode>,
    calls: Vec<FunctionCall>,
    /// Names handed to `on…` attributes, `{@attach}` and `this`, decided once
    /// the component's own functions are known (see `extract_inner`).
    handlers: Vec<Handler>,
}

struct Handler {
    call: FunctionCall,
    /// The attribute can only hold a function: a DOM event (`onclick`), a
    /// legacy `on:` directive, `{@attach}`, `<svelte:component this>`.
    certain: bool,
}

/// DOM / window / document events, as `on<event>` attributes. An `on…`
/// attribute outside this list is a component prop that may hold anything.
const DOM_EVENTS: &[&str] = &[
    "abort",
    "animationcancel",
    "animationend",
    "animationiteration",
    "animationstart",
    "auxclick",
    "beforeinput",
    "beforetoggle",
    "beforeunload",
    "blur",
    "cancel",
    "canplay",
    "canplaythrough",
    "change",
    "click",
    "close",
    "compositionend",
    "compositionstart",
    "compositionupdate",
    "contextmenu",
    "copy",
    "cuechange",
    "cut",
    "dblclick",
    "drag",
    "dragend",
    "dragenter",
    "dragleave",
    "dragover",
    "dragstart",
    "drop",
    "durationchange",
    "emptied",
    "ended",
    "error",
    "focus",
    "focusin",
    "focusout",
    "formdata",
    "fullscreenchange",
    "gotpointercapture",
    "hashchange",
    "input",
    "invalid",
    "keydown",
    "keypress",
    "keyup",
    "languagechange",
    "load",
    "loadeddata",
    "loadedmetadata",
    "loadstart",
    "lostpointercapture",
    "message",
    "messageerror",
    "mousedown",
    "mouseenter",
    "mouseleave",
    "mousemove",
    "mouseout",
    "mouseover",
    "mouseup",
    "offline",
    "online",
    "pagehide",
    "pageshow",
    "paste",
    "pause",
    "play",
    "playing",
    "pointercancel",
    "pointerdown",
    "pointerenter",
    "pointerleave",
    "pointermove",
    "pointerout",
    "pointerover",
    "pointerup",
    "popstate",
    "progress",
    "ratechange",
    "reset",
    "resize",
    "scroll",
    "scrollend",
    "securitypolicyviolation",
    "seeked",
    "seeking",
    "select",
    "selectionchange",
    "selectstart",
    "slotchange",
    "stalled",
    "storage",
    "submit",
    "suspend",
    "timeupdate",
    "toggle",
    "touchcancel",
    "touchend",
    "touchmove",
    "touchstart",
    "transitioncancel",
    "transitionend",
    "transitionrun",
    "transitionstart",
    "unhandledrejection",
    "unload",
    "visibilitychange",
    "volumechange",
    "waiting",
    "wheel",
    // Svelte's own transition events
    "introstart",
    "introend",
    "outrostart",
    "outroend",
];

/// `onclick` (DOM event, case-insensitive like the DOM) or `on:click` (legacy directive).
fn is_event_attribute(name: &str) -> bool {
    if name.starts_with("on:") {
        return true;
    }
    name.strip_prefix("on")
        .is_some_and(|event| DOM_EVENTS.contains(&event.to_ascii_lowercase().as_str()))
}

impl Markup<'_, '_> {
    fn walk(&mut self, node: &Node, caller: &str) -> Result<()> {
        match node.kind() {
            "script_element" | "style_element" | "comment" => return Ok(()),
            "snippet_statement" => return self.snippet(node),
            "if_start" | "else_if_start" | "each_start" | "await_start" | "then_start"
            | "catch_start" => self.complexity += 1,
            _ => {}
        }

        match node.kind() {
            "tag_name" => self.tag(node, caller)?,
            "attribute" => {
                self.attribute(node, caller)?;
                return Ok(());
            }
            "each_start" => {
                // `{#each items as item, i (item.id)}`: only the collection is
                // an expression; the parameter is a pattern.
                if let Some(collection) = node.child_by_field_name("identifier") {
                    self.expression(&collection, caller)?;
                }
                return Ok(());
            }
            "await_start" => {
                // `{#await load(a) then v}`: the promise ends at a top-level
                // `then` / `catch` keyword (not one inside a string or call).
                for text in children_of_kind(node, "svelte_raw_text") {
                    let raw = get_text(&text, self.source).unwrap_or_default();
                    let end = await_promise_end(raw);
                    let end_point = advance(text.start_position(), &raw[..end]);
                    self.expression_bytes(
                        text.start_byte(),
                        text.start_byte() + end,
                        text.start_position(),
                        end_point,
                        caller,
                    )?;
                }
                return Ok(());
            }
            "then_start" | "catch_start" => return Ok(()), // binding patterns
            "svelte_raw_text" => {
                self.expression(node, caller)?;
                return Ok(());
            }
            _ => {}
        }

        for child in node.children(&mut node.walk()) {
            self.walk(&child, caller)?;
        }
        Ok(())
    }

    /// `{#snippet name(params)} … {/snippet}` becomes a function; its body's
    /// calls are its own.
    fn snippet(&mut self, node: &Node) -> Result<()> {
        let start = children_of_kind(node, "snippet_start").into_iter().next();
        let name = start
            .and_then(|s| children_of_kind(&s, "snippet_name").into_iter().next())
            .and_then(|n| get_text(&n, self.source))
            .unwrap_or("snippet")
            .to_string();
        let params = start
            .and_then(|s| children_of_kind(&s, "svelte_raw_text").into_iter().next())
            .and_then(|p| get_text(&p, self.source))
            .map(snippet_params)
            .unwrap_or_default();
        let line_start = node.start_position().row as u32 + 1;
        let id = format!("{}:{}:{}", self.file_path, name, line_start);

        let outer = std::mem::replace(&mut self.complexity, 1);
        for child in node.children(&mut node.walk()) {
            if child.kind() == "snippet_start" {
                continue;
            }
            self.walk(&child, &id)?;
        }
        let complexity = std::mem::replace(&mut self.complexity, outer);

        self.snippets.push(FunctionNode {
            name,
            visibility: Visibility::Private,
            params,
            return_type: None,
            generics: Vec::new(),
            is_async: false,
            is_unsafe: false,
            complexity,
            file_path: self.file_path.to_string(),
            line_start,
            line_end: node.end_position().row as u32 + 1,
            docstring: None,
            owner: None,
        });
        Ok(())
    }

    /// `<Child …>` / `<ns.Child …>` is a use of the component `Child`.
    fn tag(&mut self, node: &Node, caller: &str) -> Result<()> {
        let Some(tag) = get_text(node, self.source) else {
            return Ok(());
        };
        let is_end_tag = node.parent().is_some_and(|p| p.kind() == "end_tag");
        if is_end_tag || tag.contains(':') {
            return Ok(()); // `svelte:*` elements; `<svelte:component this={X}>` via its attribute
        }
        let last = tag.rsplit('.').next().unwrap_or(tag);
        let is_component = tag.contains('.') || tag.starts_with(|c: char| c.is_uppercase());
        if is_component && last != self.own_name && !last.is_empty() {
            self.calls.push(call(caller, last.to_string(), node));
        }
        Ok(())
    }

    fn attribute(&mut self, node: &Node, caller: &str) -> Result<()> {
        let name_node = children_of_kind(node, "attribute_name").into_iter().next();
        let name = name_node
            .and_then(|n| get_text(&n, self.source))
            .unwrap_or_default();
        // `{@attach expr}` and the attribute's value expression(s).
        let mut values = Vec::new();
        let mut attach = false;
        collect_raw_texts(node, &mut values);
        if let Some(tag) = children_of_kind(node, "attach_tag").into_iter().next() {
            attach = true;
            values.clear();
            collect_raw_texts(&tag, &mut values);
        }

        // `use:tooltip`, `transition:fade|local`, `in:fly`, `out:x`, `animate:flip`
        if let Some((directive, rest)) = name.split_once(':') {
            if matches!(directive, "use" | "transition" | "in" | "out" | "animate") {
                let target = rest.split('|').next().unwrap_or(rest);
                let target = target.rsplit('.').next().unwrap_or(target);
                if !target.is_empty() && !target.starts_with('$') {
                    if let Some(n) = name_node {
                        self.calls.push(call(caller, target.to_string(), &n));
                    }
                }
            }
        }

        let is_event = is_event_attribute(name);
        // `onpick={choose}` on a component: a callback prop, decided later.
        let maybe_handler = name.len() > 2
            && name.starts_with("on")
            && name[2..].starts_with(|c: char| c.is_ascii_lowercase());
        let is_component_target = name == "this"
            && node
                .parent()
                .and_then(|t| children_of_kind(&t, "tag_name").into_iter().next())
                .and_then(|t| get_text(&t, self.source))
                == Some("svelte:component");

        let certain = attach || is_event || is_component_target;
        for value in values {
            let tree = self.expression(&value, caller)?;
            if certain || maybe_handler {
                // `onclick={save}` / `{@attach tip}` hand a function over: the
                // component calls it.
                if let Some(tree) = tree {
                    if let Some(name) = sole_reference(&tree.root_node(), self.source) {
                        self.handlers.push(Handler {
                            call: call(caller, name, &value),
                            certain,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    fn expression(&mut self, node: &Node, caller: &str) -> Result<Option<Tree>> {
        self.expression_bytes(
            node.start_byte(),
            node.end_byte(),
            node.start_position(),
            node.end_position(),
            caller,
        )
    }

    /// Parse `source[start..end]` as TypeScript, in place, and record its calls.
    fn expression_bytes(
        &mut self,
        start: usize,
        end: usize,
        start_point: Point,
        end_point: Point,
        caller: &str,
    ) -> Result<Option<Tree>> {
        let text = &self.source[start..end];
        if text.trim().is_empty() {
            return Ok(None);
        }
        let range = Range {
            start_byte: start,
            end_byte: end,
            start_point,
            end_point,
        };
        let tree = parse_ranges(self.ts, self.source, &[range])?;
        collect_all_calls(&tree.root_node(), self.source, caller, &mut self.calls);
        Ok(Some(tree))
    }
}

/// The single name an expression consists of: `save` or `handlers.save`.
fn sole_reference(program: &Node, source: &str) -> Option<String> {
    let statement = program.named_child(0)?;
    if program.named_child_count() != 1 || statement.kind() != "expression_statement" {
        return None;
    }
    let expr = statement.named_child(0)?;
    referenced_name(&expr, source)
}

/// `item: Item, index = 0` → `[item: Item, index]`.
fn snippet_params(raw: &str) -> Vec<Parameter> {
    split_top_level(raw)
        .into_iter()
        .filter_map(|p| {
            // A default value starts at the first top-level `=` that is an
            // assignment, not part of `=>`, `==`, `<=`, `>=` or `!=`.
            let p = match find_top_level(&p, |i, b| b[i] == b'=' && is_assignment(b, i)) {
                Some(eq) => &p[..eq],
                None => p.as_str(),
            };
            let (name, ty) = match find_top_level(p, |i, b| b[i] == b':') {
                Some(colon) => (&p[..colon], Some(p[colon + 1..].trim().to_string())),
                None => (p, None),
            };
            let name = name.trim().trim_end_matches('?').trim();
            (!name.is_empty()).then(|| Parameter {
                name: name.to_string(),
                type_name: ty.filter(|t| !t.is_empty()),
            })
        })
        .collect()
}

/// `=` at `i` is an assignment, not one character of `=>`, `==`, `===`,
/// `<=`, `>=` or `!=`.
fn is_assignment(b: &[u8], i: usize) -> bool {
    let next = b.get(i + 1).copied();
    let prev = i.checked_sub(1).map(|p| b[p]);
    !matches!(next, Some(b'>' | b'=')) && !matches!(prev, Some(b'=' | b'<' | b'>' | b'!'))
}

/// Where the promise of `{#await promise then value}` ends: before the first
/// top-level `then` or `catch` keyword (any whitespace before it), or the
/// whole text. The whitespace before the keyword is not part of it.
fn await_promise_end(raw: &str) -> usize {
    let end = find_top_level(raw, |i, b| {
        let after_space = i > 0 && b[i - 1].is_ascii_whitespace();
        let keyword = ["then", "catch"]
            .iter()
            .find(|kw| b[i..].starts_with(kw.as_bytes()));
        let bounded = keyword.is_some_and(|kw| {
            b.get(i + kw.len())
                .is_none_or(|c| !(c.is_ascii_alphanumeric() || *c == b'_' || *c == b'$'))
        });
        after_space && bounded
    })
    .unwrap_or(raw.len());
    raw[..end].trim_end().len()
}

// ============================================================================
// Helpers
// ============================================================================

fn parse_ranges(ts: &mut Parser, source: &str, ranges: &[Range]) -> Result<Tree> {
    ts.set_included_ranges(ranges)
        .map_err(|e| anyhow::anyhow!("invalid injection ranges: {e:?}"))?;
    ts.parse(source, None)
        .context("TypeScript injection parse failed")
}

fn children_of_kind<'t>(node: &Node<'t>, kind: &str) -> Vec<Node<'t>> {
    node.children(&mut node.walk())
        .filter(|c| c.kind() == kind)
        .collect()
}

fn collect_raw_texts<'t>(node: &Node<'t>, out: &mut Vec<Node<'t>>) {
    if node.kind() == "svelte_raw_text" {
        out.push(*node);
        return;
    }
    for child in node.children(&mut node.walk()) {
        collect_raw_texts(&child, out);
    }
}

/// The value of a plain attribute on a `<script>` start tag.
fn start_tag_attribute(script: &Node, source: &str, name: &str) -> Option<String> {
    let tag = children_of_kind(script, "start_tag").into_iter().next()?;
    for attr in children_of_kind(&tag, "attribute") {
        let attr_name = children_of_kind(&attr, "attribute_name")
            .into_iter()
            .next()
            .and_then(|n| get_text(&n, source));
        if attr_name == Some(name) {
            let mut value = None;
            for child in attr.children(&mut attr.walk()) {
                match child.kind() {
                    "quoted_attribute_value" | "attribute_value" => {
                        value = get_text(&child, source)
                            .map(|v| v.trim_matches(|c| c == '"' || c == '\'').to_string());
                    }
                    _ => {}
                }
            }
            return value;
        }
    }
    None
}

/// The first byte index `i` of `raw`, outside strings and brackets, for which
/// `pred(i, bytes)` holds. Brackets are `()[]{}<>`; the `>` of an arrow `=>` is
/// not one, and the depth never goes below zero, so a stray closer cannot hide
/// the rest of the text.
fn find_top_level(raw: &str, mut pred: impl FnMut(usize, &[u8]) -> bool) -> Option<usize> {
    let b = raw.as_bytes();
    let mut depth = 0u32;
    let mut quote: Option<u8> = None;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if let Some(q) = quote {
            if c == b'\\' {
                i += 2;
                continue;
            }
            if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match c {
            b'\'' | b'"' | b'`' => quote = Some(c),
            b'(' | b'[' | b'{' | b'<' => depth += 1,
            b'>' if i > 0 && b[i - 1] == b'=' => {} // arrow `=>`
            b')' | b']' | b'}' | b'>' => depth = depth.saturating_sub(1),
            _ if depth == 0 && pred(i, b) => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

/// Split on commas that are not nested in brackets or strings.
fn split_top_level(raw: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut rest = raw;
    while let Some(comma) = find_top_level(rest, |i, b| b[i] == b',') {
        parts.push(rest[..comma].trim().to_string());
        rest = &rest[comma + 1..];
    }
    parts.push(rest.trim().to_string());
    parts.retain(|p| !p.is_empty());
    parts
}

/// The position reached from `start` after `text`.
fn advance(start: Point, text: &str) -> Point {
    match text.rfind('\n') {
        Some(nl) => Point {
            row: start.row + text.bytes().filter(|&c| c == b'\n').count(),
            column: text.len() - nl - 1,
        },
        None => Point {
            row: start.row,
            column: start.column + text.len(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_names_follow_the_compiler() {
        assert_eq!(component_name("src/lib/EventForm.svelte"), "EventForm");
        assert_eq!(component_name("src/routes/+page.svelte"), "_page");
        assert_eq!(component_name("src/routes/+layout@.svelte"), "_layout_");
        assert_eq!(component_name("src/lib/date-picker.svelte"), "Date_picker");
        assert_eq!(component_name("src/lib/Card/index.svelte"), "Card");
    }

    #[test]
    fn component_names_never_start_with_a_digit_and_src_is_no_name() {
        // `404.svelte` → `_404`: an identifier never starts with a digit.
        assert_eq!(component_name("src/routes/404.svelte"), "_404");
        // `index` keeps its name when the directory is `src` or absent.
        assert_eq!(component_name("src/index.svelte"), "Index");
        assert_eq!(component_name("index.svelte"), "Index");
        assert_eq!(component_name(""), "Component");
    }

    #[test]
    fn snippet_params_keep_names_and_types() {
        let p = snippet_params("item: Item<{ a: 1, b: 2 }>, index = 0, opt?: string");
        let names: Vec<_> = p.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["item", "index", "opt"]);
        assert_eq!(p[0].type_name.as_deref(), Some("Item<{ a: 1, b: 2 }>"));
        assert_eq!(p[1].type_name, None);
    }

    #[test]
    fn advance_counts_bytes_after_the_last_newline() {
        let start = Point { row: 4, column: 7 };
        assert_eq!(advance(start, "ab"), Point { row: 4, column: 9 });
        assert_eq!(advance(start, "ab\né"), Point { row: 5, column: 2 });
        assert_eq!(advance(start, "a\n\nxy"), Point { row: 6, column: 2 });
    }

    #[test]
    fn arrow_types_do_not_swallow_the_next_parameters() {
        // Review #1435: `>` of `=>` was counted as a closing bracket, and the
        // type was cut at its first `=`.
        let p = snippet_params("cb: (x: Item) => void, i: number");
        let got: Vec<(&str, Option<&str>)> = p
            .iter()
            .map(|p| (p.name.as_str(), p.type_name.as_deref()))
            .collect();
        assert_eq!(
            got,
            [("cb", Some("(x: Item) => void")), ("i", Some("number"))]
        );

        let p = snippet_params("fn: (a: A) => B = noop, n = 1, ok = a >= b");
        let got: Vec<(&str, Option<&str>)> = p
            .iter()
            .map(|p| (p.name.as_str(), p.type_name.as_deref()))
            .collect();
        assert_eq!(
            got,
            [("fn", Some("(a: A) => B")), ("n", None), ("ok", None)]
        );

        assert_eq!(
            split_top_level("T extends (a: A) => B, U"),
            ["T extends (a: A) => B", "U"]
        );
        // An arrow inside angle brackets must not close them.
        assert_eq!(
            split_top_level("cb: Fn<(x: A) => B, C>, n"),
            ["cb: Fn<(x: A) => B, C>", "n"]
        );
        assert_eq!(
            split_top_level("a > b, c"),
            ["a > b", "c"],
            "a stray closer stays at depth 0"
        );
    }

    #[test]
    fn the_await_promise_ends_at_a_top_level_keyword() {
        assert_eq!(
            &"load(a) then v"[..await_promise_end("load(a) then v")],
            "load(a)"
        );
        assert_eq!(
            &"load(a)\tthen v"[..await_promise_end("load(a)\tthen v")],
            "load(a)"
        );
        assert_eq!(&"p catch e"[..await_promise_end("p catch e")], "p");
        let raw = r#"fetchAll(" then ") then v"#;
        assert_eq!(&raw[..await_promise_end(raw)], r#"fetchAll(" then ")"#);
        assert_eq!(await_promise_end("thenable"), "thenable".len());
        assert_eq!(await_promise_end("p.thenable"), "p.thenable".len());
    }

    #[test]
    fn only_dom_events_are_certain_handlers() {
        for name in [
            "onclick",
            "onmouseenter",
            "onKeyDown",
            "on:click",
            "ononline",
        ] {
            assert!(is_event_attribute(name), "{name}");
        }
        for name in ["online", "once", "onboarding", "onpick", "open", "options"] {
            assert!(!is_event_attribute(name), "{name}");
        }
    }
}
