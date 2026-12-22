//! Svelte 5 grammar for tree-sitter.
//!
//! Vendored from tree-sitter-grammars/tree-sitter-svelte v1.0.2 (grammar ABI 14),
//! plus a local `{@attach expr}` rule (see `attach.patch`).
//!
//! The grammar parses the component STRUCTURE: elements, components, attributes,
//! blocks (`{#if}`, `{#each}`, `{#await}`, `{#key}`, `{#snippet}`) and tags
//! (`{@render}`, `{@html}`, `{@const}`, `{@debug}`, `{@attach}`). Script bodies
//! (`raw_text`) and expressions (`svelte_raw_text`) are opaque leaves, meant to be
//! parsed by a JavaScript/TypeScript grammar through tree-sitter injection
//! (`Parser::set_included_ranges`).

use tree_sitter_language::LanguageFn;

extern "C" {
    fn tree_sitter_svelte() -> *const ();
}

/// The tree-sitter [`LanguageFn`] for the Svelte grammar.
pub const LANGUAGE: LanguageFn = unsafe { LanguageFn::from_raw(tree_sitter_svelte) };

/// The content of the [`node-types.json`] file for this grammar.
pub const NODE_TYPES: &str = include_str!("node-types.json");

#[cfg(test)]
mod tests {
    fn parse(src: &str) -> tree_sitter::Tree {
        let mut parser = tree_sitter::Parser::new();
        parser
            .set_language(&super::LANGUAGE.into())
            .expect("Svelte grammar loads");
        parser.parse(src, None).expect("parse")
    }

    #[test]
    fn parses_svelte5_component() {
        let src = r#"<script lang="ts">
  let { items, onpick }: Props = $props();
</script>

{#snippet row(item)}
  <Row {item} onclick={() => onpick(item)} />
{/snippet}

<ul {@attach observe(items.length)}>
  {#each items as item (item.id)}{@render row(item)}{/each}
</ul>
"#;
        let tree = parse(src);
        let sexp = tree.root_node().to_sexp();
        assert!(!tree.root_node().has_error(), "{sexp}");
        assert!(sexp.contains("attach_tag"), "{sexp}");
        assert!(sexp.contains("render_tag"), "{sexp}");
        assert!(sexp.contains("snippet_statement"), "{sexp}");
    }
}
