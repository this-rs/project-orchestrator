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
    ///
    /// One app per directory: when a directory holds several config files, the
    /// one SvelteKit itself would load wins (the order of [`CONFIG_FILES`]),
    /// whatever the order of `file_paths`.
    pub fn from_paths(file_paths: &[String]) -> Self {
        let mut chosen: std::collections::BTreeMap<String, (usize, String)> =
            std::collections::BTreeMap::new();
        for p in file_paths {
            let p = p.replace('\\', "/");
            let (dir, file) = p.rsplit_once('/').unwrap_or(("", p.as_str()));
            let Some(rank) = CONFIG_FILES.iter().position(|c| *c == file) else {
                continue;
            };
            let better = chosen.get(dir).is_none_or(|(r, _)| rank < *r);
            if better {
                chosen.insert(dir.to_string(), (rank, p.clone()));
            }
        }
        Self::from_apps(
            chosen
                .into_iter()
                .map(|(dir, (_, config))| {
                    KitApp::new(&dir, &std::fs::read_to_string(&config).unwrap_or_default())
                })
                .collect(),
        )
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
            root: root.replace('\\', "/").trim_end_matches('/').to_string(),
            aliases,
        }
    }

    /// `$lib/api` → `<root>/src/lib/api`; `None` when no alias matches. An
    /// alias to an absolute path (`'/opt/shared'`) is not prefixed by the root.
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
            if !self.root.is_empty() && !is_absolute(target) {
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

/// `/opt/x` or `C:/x`.
fn is_absolute(path: &str) -> bool {
    path.starts_with('/')
        || (path.len() > 2 && path.as_bytes()[1] == b':' && path.as_bytes()[2] == b'/')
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
    fn an_alias_to_an_absolute_path_keeps_it() {
        let app = KitApp::new(
            "/repo/frontend",
            "export default { kit: { alias: { $shared: '/opt/shared' } } };",
        );
        assert_eq!(
            app.expand("$shared/x").as_deref(),
            Some("/opt/shared/x"),
            "the app root must not be prefixed to an absolute target"
        );
    }

    #[test]
    fn two_configs_in_one_directory_resolve_to_the_one_sveltekit_loads() {
        let dir = std::env::temp_dir().join(format!("po-kit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let js = dir.join("svelte.config.js");
        let ts = dir.join("svelte.config.ts");
        std::fs::write(&js, "export default { kit: { alias: { $from_js: 'a' } } };").unwrap();
        std::fs::write(&ts, "export default { kit: { alias: { $from_ts: 'b' } } };").unwrap();
        let (js, ts) = (
            js.to_string_lossy().into_owned(),
            ts.to_string_lossy().into_owned(),
        );
        for order in [vec![js.clone(), ts.clone()], vec![ts.clone(), js.clone()]] {
            let apps = SvelteKitApps::from_paths(&order);
            assert_eq!(apps.apps.len(), 1, "one app per directory");
            let aliases: Vec<&str> = apps.apps[0]
                .aliases
                .iter()
                .map(|(a, _)| a.as_str())
                .collect();
            assert!(
                aliases.contains(&"$from_js"),
                "svelte.config.js comes first: {aliases:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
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

    /// The watcher's single-file path: the app is found by walking UP from the
    /// source file to the nearest `svelte.config.*`; nothing above means no app.
    #[test]
    fn discover_walks_up_to_the_nearest_config_or_finds_no_app() {
        let dir = std::env::temp_dir().join(format!("po-kit-discover-{}", std::process::id()));
        let app = dir.join("apps").join("admin");
        std::fs::create_dir_all(app.join("src").join("routes")).unwrap();
        std::fs::write(
            app.join("svelte.config.js"),
            "export default { kit: { alias: { $ui: 'src/ui' } } };",
        )
        .unwrap();
        let page = app.join("src").join("routes").join("+page.svelte");
        let page = page.to_string_lossy().replace('\\', "/");

        let apps = SvelteKitApps::discover(&page);
        assert!(!apps.is_empty());
        let found = apps.app_for(&page).expect("the enclosing app");
        assert_eq!(found.root, app.to_string_lossy().replace('\\', "/"));
        assert_eq!(
            found.expand("$ui/Button.svelte"),
            Some(format!("{}/src/ui/Button.svelte", found.root))
        );

        // No config in any directory above: no app at all.
        let lonely = dir.join("elsewhere").join("x.ts");
        std::fs::create_dir_all(lonely.parent().unwrap()).unwrap();
        let lonely = lonely.to_string_lossy().replace('\\', "/");
        let none = SvelteKitApps::discover(&lonely);
        assert!(none.is_empty());
        assert!(none.app_for(&lonely).is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Only `kit.alias` string pairs are aliases: a spread, a numeric or
    /// computed key, a non-string target, Vite's own `resolve.alias` and an
    /// `alias` that is not an object literal are all left out.
    #[test]
    fn alias_objects_keep_only_string_pairs_under_kit() {
        let app = KitApp::new(
            "/repo",
            r#"
const shared = {};
export default {
  vite: { resolve: { alias: { '@vite': 'src/vite' } } },
  kit: {
    alias: {
      ...shared,
      1: 'src/one',
      [shared.k]: 'src/k',
      $num: 42,
      $tpl: `src/tpl`,
      $ok: 'src/ok',
    },
  },
};
"#,
        );
        let mut aliases = app.aliases.clone();
        aliases.sort();
        assert_eq!(
            aliases,
            [
                ("$lib".to_string(), "src/lib".to_string()),
                ("$ok".to_string(), "src/ok".to_string()),
            ]
        );

        let app = KitApp::new("/repo", "export default { kit: { alias: shared } };");
        assert_eq!(app.aliases, [("$lib".to_string(), "src/lib".to_string())]);
    }
}
