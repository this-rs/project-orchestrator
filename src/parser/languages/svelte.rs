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
                    g.split(|c: char| c.is_whitespace() || c == '=')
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
    };
    markup.walk(root, &component_id)?;
    component.complexity = markup.complexity;
    let Markup {
        snippets, calls, ..
    } = markup;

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
                // `{#await load(a) then v}`: the promise ends at `then`/`catch`.
                for text in children_of_kind(node, "svelte_raw_text") {
                    let raw = get_text(&text, self.source).unwrap_or_default();
                    let end = [" then", " catch", "\nthen", "\ncatch"]
                        .iter()
                        .filter_map(|kw| raw.find(kw))
                        .min()
                        .unwrap_or(raw.len());
                    self.expression_bytes(text.start_byte(), text.start_byte() + end, caller)?;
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

        let is_handler = attach
            || name.starts_with("on:")
            || (name.len() > 2
                && name.starts_with("on")
                && name[2..].starts_with(|c: char| c.is_ascii_lowercase()));
        let is_component_target = name == "this"
            && node
                .parent()
                .and_then(|t| children_of_kind(&t, "tag_name").into_iter().next())
                .and_then(|t| get_text(&t, self.source))
                == Some("svelte:component");

        for value in values {
            let tree = self.expression(&value, caller)?;
            if is_handler || is_component_target {
                // `onclick={save}` / `{@attach tip}` hand a function over: the
                // component calls it.
                if let Some(tree) = tree {
                    if let Some(name) = sole_reference(&tree.root_node(), self.source) {
                        self.calls.push(call(caller, name, &value));
                    }
                }
            }
        }
        Ok(())
    }

    fn expression(&mut self, node: &Node, caller: &str) -> Result<Option<Tree>> {
        self.expression_bytes(node.start_byte(), node.end_byte(), caller)
    }

    /// Parse `source[start..end]` as TypeScript, in place, and record its calls.
    fn expression_bytes(&mut self, start: usize, end: usize, caller: &str) -> Result<Option<Tree>> {
        let text = &self.source[start..end];
        if text.trim().is_empty() {
            return Ok(None);
        }
        let range = Range {
            start_byte: start,
            end_byte: end,
            start_point: point_at(self.source, start),
            end_point: point_at(self.source, end),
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
            let (name, ty) = match p.split_once(':') {
                Some((n, t)) => (n, Some(t.split('=').next().unwrap_or(t).trim().to_string())),
                None => (p.as_str(), None),
            };
            let name = name
                .split('=')
                .next()
                .unwrap_or(name)
                .trim()
                .trim_end_matches('?');
            (!name.is_empty()).then(|| Parameter {
                name: name.to_string(),
                type_name: ty.filter(|t| !t.is_empty()),
            })
        })
        .collect()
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

/// Split on commas that are not nested in brackets, braces, parentheses,
/// angle brackets or strings.
fn split_top_level(raw: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut current = String::new();
    for c in raw.chars() {
        match quote {
            Some(q) => {
                if c == q {
                    quote = None;
                }
            }
            None => match c {
                '\'' | '"' | '`' => quote = Some(c),
                '(' | '[' | '{' | '<' => depth += 1,
                ')' | ']' | '}' | '>' => depth -= 1,
                ',' if depth == 0 => {
                    parts.push(std::mem::take(&mut current).trim().to_string());
                    continue;
                }
                _ => {}
            },
        }
        current.push(c);
    }
    let last = current.trim();
    if !last.is_empty() {
        parts.push(last.to_string());
    }
    parts.retain(|p| !p.is_empty());
    parts
}

/// Row/column (in bytes) of `byte` in `source`.
fn point_at(source: &str, byte: usize) -> Point {
    let before = &source.as_bytes()[..byte];
    let row = before.iter().filter(|&&b| b == b'\n').count();
    let column = before
        .iter()
        .rposition(|&b| b == b'\n')
        .map(|nl| byte - nl - 1)
        .unwrap_or(byte);
    Point { row, column }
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
    fn snippet_params_keep_names_and_types() {
        let p = snippet_params("item: Item<{ a: 1, b: 2 }>, index = 0, opt?: string");
        let names: Vec<_> = p.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["item", "index", "opt"]);
        assert_eq!(p[0].type_name.as_deref(), Some("Item<{ a: 1, b: 2 }>"));
        assert_eq!(p[1].type_name, None);
    }

    #[test]
    fn point_at_counts_bytes_after_the_last_newline() {
        let s = "ab\né\nxy";
        assert_eq!(point_at(s, 0), Point { row: 0, column: 0 });
        assert_eq!(point_at(s, 3), Point { row: 1, column: 0 });
        assert_eq!(point_at(s, 6), Point { row: 2, column: 0 });
        assert_eq!(point_at(s, 7), Point { row: 2, column: 1 });
    }
}
