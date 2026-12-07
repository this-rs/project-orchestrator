//! SvelteKit import aliases and the TypeScript/Svelte module lookup order.
//!
//! SvelteKit gives every app `$lib` (→ `src/lib`) plus the aliases declared in
//! `svelte.config.js` under `kit.alias`. It also exposes framework modules
//! that exist on no disk — `$app/*`, `$env/*`, `$service-worker` and the
//! generated `./$types` — which are deliberately left unresolved.
//!
//! The aliases are read from the config file STATICALLY: the file is parsed
//! with the TypeScript grammar and only string literals under `kit.alias` are
//! kept. Nothing is executed.

use std::path::Path;

/// Config file names SvelteKit looks for, in its own order.
pub const CONFIG_FILES: &[&str] = &[
    "svelte.config.js",
    "svelte.config.mjs",
    "svelte.config.ts",
    "svelte.config.cjs",
];

/// One SvelteKit app: its root directory and its aliases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KitApp {
    /// Directory holding the config file, without trailing slash.
    pub root: String,
    /// `(alias, target)` pairs, longest alias first. Targets are relative to
    /// `root`, without `./` or trailing slash. Always contains `$lib`.
    pub aliases: Vec<(String, String)>,
}

/// Every SvelteKit app of a project (a monorepo may hold several).
#[derive(Debug, Clone, Default)]
pub struct SvelteKitApps {
    apps: Vec<KitApp>,
}

impl SvelteKitApps {
    /// Find the apps among `file_paths` (the synced files of a project, which
    /// include the `.js`/`.ts` config files) and read their aliases from disk.
    pub fn from_paths(file_paths: &[String]) -> Self {
        let mut apps: Vec<KitApp> = file_paths
            .iter()
            .filter_map(|p| {
                let p = p.replace('\\', "/");
                let (dir, file) = p.rsplit_once('/').unwrap_or(("", p.as_str()));
                CONFIG_FILES.contains(&file).then(|| {
                    let config = std::fs::read_to_string(&p).unwrap_or_default();
                    KitApp::new(dir, &config)
                })
            })
            .collect();
        apps.sort_by(|a, b| b.root.len().cmp(&a.root.len()));
        apps.dedup_by(|a, b| a.root == b.root);
        Self { apps }
    }

    /// Find the app enclosing `source_file` by walking up the filesystem.
    /// For the single-file (watcher) path, which has no project file list.
    pub fn discover(source_file: &str) -> Self {
        let mut dir = Path::new(source_file).parent();
        while let Some(d) = dir {
            for name in CONFIG_FILES {
                let config = d.join(name);
                if config.is_file() {
                    let text = std::fs::read_to_string(&config).unwrap_or_default();
                    return Self {
                        apps: vec![KitApp::new(&d.to_string_lossy(), &text)],
                    };
                }
            }
            dir = d.parent();
        }
        Self::default()
    }

    /// Build from already-known apps (tests, callers that read configs themselves).
    pub fn from_apps(mut apps: Vec<KitApp>) -> Self {
        apps.sort_by(|a, b| b.root.len().cmp(&a.root.len()));
        Self { apps }
    }

    pub fn is_empty(&self) -> bool {
        self.apps.is_empty()
    }

    /// The app whose root encloses `source_file` (the innermost one).
    pub fn app_for(&self, source_file: &str) -> Option<&KitApp> {
        let source = source_file.replace('\\', "/");
        self.apps
            .iter()
            .find(|app| app.root.is_empty() || source.starts_with(&format!("{}/", app.root)))
    }
}

impl KitApp {
    pub fn new(root: &str, config_source: &str) -> Self {
        let mut aliases = read_kit_aliases(config_source);
        if !aliases.iter().any(|(a, _)| a == "$lib") {
            aliases.push(("$lib".to_string(), "src/lib".to_string()));
        }
        aliases.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Self {
            root: root.trim_end_matches('/').to_string(),
            aliases,
        }
    }

    /// `$lib/api` → `<root>/src/lib/api`; `None` when no alias matches.
    pub fn expand(&self, import_path: &str) -> Option<String> {
        self.aliases.iter().find_map(|(alias, target)| {
            let rest = if import_path == alias {
                ""
            } else {
                import_path
                    .strip_prefix(alias.as_str())?
                    .strip_prefix('/')?
            };
            let mut path = String::new();
            if !self.root.is_empty() {
                path.push_str(&self.root);
                path.push('/');
            }
            path.push_str(target);
            if !rest.is_empty() {
                if !target.is_empty() {
                    path.push('/');
                }
                path.push_str(rest);
            }
            Some(path)
        })
    }
}

/// A module SvelteKit or Vite provides at build time, with no file behind it:
/// `$app/navigation`, `$env/static/public`, `$service-worker`, `./$types`.
pub fn is_framework_module(import_path: &str) -> bool {
    import_path.starts_with("$app/")
        || import_path.starts_with("$env/")
        || import_path == "$service-worker"
        || import_path.ends_with("/$types")
        || import_path == "$types"
}

/// The files an import of `target` may designate, in the order Vite tries
/// them: the exact path, then the TypeScript/JavaScript extensions (which
/// also covers `./store.svelte` → `store.svelte.ts`), then the TypeScript
/// source of an ESM `.js` specifier (`./util.js` → `util.ts`), then an index.
pub fn module_candidates(target: &str) -> Vec<String> {
    let mut out = vec![target.to_string()];
    for ext in ["ts", "tsx", "js", "jsx", "mts", "mjs"] {
        out.push(format!("{target}.{ext}"));
    }
    for (js, ts) in [
        (".js", ".ts"),
        (".js", ".tsx"),
        (".jsx", ".tsx"),
        (".mjs", ".mts"),
    ] {
        if let Some(stem) = target.strip_suffix(js) {
            out.push(format!("{stem}{ts}"));
        }
    }
    for idx in ["index.ts", "index.tsx", "index.js", "index.jsx"] {
        out.push(format!("{target}/{idx}"));
    }
    out
}

/// Extensions a module file may have — `target` itself is only a candidate
/// when it names a file of one of these kinds, never a bare directory.
pub fn has_module_extension(path: &str) -> bool {
    let file = path.rsplit('/').next().unwrap_or(path);
    [
        ".ts", ".tsx", ".js", ".jsx", ".mts", ".mjs", ".cjs", ".svelte",
    ]
    .iter()
    .any(|ext| file.ends_with(ext))
}

/// `kit.alias` string pairs of a `svelte.config.*` source.
fn read_kit_aliases(config_source: &str) -> Vec<(String, String)> {
    let mut parser = tree_sitter::Parser::new();
    if parser
        .set_language(&tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into())
        .is_err()
    {
        return Vec::new();
    }
    let Some(tree) = parser.parse(config_source, None) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    find_alias_objects(&tree.root_node(), config_source, &mut out);
    out
}

fn find_alias_objects(node: &tree_sitter::Node, src: &str, out: &mut Vec<(String, String)>) {
    // `alias: { … }` directly inside `kit: { … }`
    if node.kind() == "pair" && key_of(node, src).as_deref() == Some("alias") {
        let in_kit = node
            .parent()
            .and_then(|obj| obj.parent())
            .filter(|p| p.kind() == "pair")
            .and_then(|p| key_of(&p, src))
            .as_deref()
            == Some("kit");
        if let (true, Some(obj)) = (in_kit, node.child_by_field_name("value")) {
            if obj.kind() == "object" {
                for pair in obj.named_children(&mut obj.walk()) {
                    if pair.kind() != "pair" {
                        continue;
                    }
                    let value = pair
                        .child_by_field_name("value")
                        .filter(|v| v.kind() == "string")
                        .and_then(|v| string_value(&v, src));
                    if let (Some(alias), Some(target)) = (key_of(&pair, src), value) {
                        let target = target
                            .trim_start_matches("./")
                            .trim_end_matches('/')
                            .to_string();
                        // `'$components/*': '…/*'` is the same alias with a glob.
                        let alias = alias.trim_end_matches("/*").to_string();
                        let target = target.trim_end_matches("/*").to_string();
                        out.push((alias, target));
                    }
                }
            }
            return;
        }
    }
    for child in node.named_children(&mut node.walk()) {
        find_alias_objects(&child, src, out);
    }
}

fn key_of(pair: &tree_sitter::Node, src: &str) -> Option<String> {
    let key = pair.child_by_field_name("key")?;
    match key.kind() {
        "property_identifier" => key.utf8_text(src.as_bytes()).ok().map(str::to_string),
        "string" => string_value(&key, src),
        _ => None,
    }
}

fn string_value(node: &tree_sitter::Node, src: &str) -> Option<String> {
    let text = node.utf8_text(src.as_bytes()).ok()?;
    Some(
        text.trim_matches(|c| c == '\'' || c == '"' || c == '`')
            .to_string(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"
import adapter from '@sveltejs/adapter-static';
const alias = { notThisOne: 'x' };
/** @type {import('@sveltejs/kit').Config} */
const config = {
	kit: {
		adapter: adapter(),
		alias: {
			$components: 'src/lib/components',
			'$utils/*': './src/utils/*',
			"@shared": "../shared/",
		},
	},
};
export default config;
"#;

    #[test]
    fn reads_kit_alias_statically_and_adds_lib() {
        let app = KitApp::new("/repo/frontend", CONFIG);
        let mut aliases = app.aliases.clone();
        aliases.sort();
        assert_eq!(
            aliases,
            [
                ("$components".to_string(), "src/lib/components".to_string()),
                ("$lib".to_string(), "src/lib".to_string()),
                ("$utils".to_string(), "src/utils".to_string()),
                ("@shared".to_string(), "../shared".to_string()),
            ]
        );
    }

    #[test]
    fn expands_the_longest_matching_alias() {
        let app = KitApp::new(
            "/repo/frontend",
            "export default { kit: { alias: { '$lib/ui': 'src/design' } } };",
        );
        assert_eq!(
            app.expand("$lib/ui/Button.svelte").as_deref(),
            Some("/repo/frontend/src/design/Button.svelte")
        );
        assert_eq!(
            app.expand("$lib/api").as_deref(),
            Some("/repo/frontend/src/lib/api")
        );
        assert_eq!(
            app.expand("$lib").as_deref(),
            Some("/repo/frontend/src/lib")
        );
        assert_eq!(
            app.expand("$library/x"),
            None,
            "an alias only matches a whole segment"
        );
        assert_eq!(app.expand("./x"), None);
    }

    #[test]
    fn picks_the_innermost_app() {
        let apps = SvelteKitApps {
            apps: {
                let mut v = vec![
                    KitApp::new("/repo", ""),
                    KitApp::new("/repo/apps/admin", ""),
                ];
                v.sort_by(|a, b| b.root.len().cmp(&a.root.len()));
                v
            },
        };
        assert_eq!(
            apps.app_for("/repo/apps/admin/src/x.ts").unwrap().root,
            "/repo/apps/admin"
        );
        assert_eq!(apps.app_for("/repo/src/x.ts").unwrap().root, "/repo");
        assert!(apps.app_for("/elsewhere/x.ts").is_none());
    }

    #[test]
    fn framework_modules_are_recognised() {
        for m in [
            "$app/navigation",
            "$env/static/public",
            "$service-worker",
            "./$types",
            "../$types",
        ] {
            assert!(is_framework_module(m), "{m}");
        }
        for m in ["$lib/x", "./types", "$application/x"] {
            assert!(!is_framework_module(m), "{m}");
        }
    }

    #[test]
    fn candidates_cover_svelte_modules_and_esm_specifiers() {
        let c = module_candidates("src/lib/filters/shared.svelte");
        assert_eq!(c[0], "src/lib/filters/shared.svelte");
        assert!(c.contains(&"src/lib/filters/shared.svelte.ts".to_string()));
        let c = module_candidates("src/lib/util.js");
        assert!(c.contains(&"src/lib/util.ts".to_string()));
        assert!(has_module_extension("a/Foo.svelte"));
        assert!(!has_module_extension("a/components"));
    }
}
