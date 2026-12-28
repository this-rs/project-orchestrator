# Optional Leptos desktop qualification build

This is a separate, unsigned application for Linux (Debian package) or macOS (app bundle). It uses the same native Obrain engine, cookie jar, in-process HTTP request dispatcher and WebSocket bridge as PO. The window starts on the embedded app protocol at `/next/`. It requires an already configured Obrain test profile and supports password sign-in. There is no setup wizard, OIDC return flow, Docker startup, release updater or remote window in this variant. The package does not change the default desktop build, release jobs or HTTP exposure.

## Check the inputs

Use Python 3.11+, Node 22+, Trunk and the toolchain pinned by the repository. The checks use real files from a Leptos build. The Node tests exercise the IPC adapter contract with an in-memory channel. Neither command starts the desktop application.

```sh
(cd front && trunk build --locked --release)
python3 -B desktop/leptos/check.py dist/next
node --test desktop/leptos/native.test.cjs
```

## Build, inspect and recheck

Run from a Git checkout with the native prerequisites for Tauri 2, the Cargo Tauri CLI 2.13.x and, on Linux, GTK 3, WebKitGTK 4.1, the AppIndicator development packages and `dpkg-deb`. Build on the target OS and architecture. The build copies tracked sources from the working tree into a temporary workspace. Add new source files to Git first. It compiles Leptos from scratch, includes the existing IPC modules and builds the Obrain-enabled engine and `mcp_server`. Choose a new output directory.

```sh
python3 -B desktop/leptos/build.py "$HOME/po-leptos-build"
# Linux
python3 -B desktop/leptos/build.py --verify "$HOME"/po-leptos-build/*.deb
# macOS
python3 -B desktop/leptos/build.py --verify "$HOME"/po-leptos-build/*.app
```

The build checks both copies of the frontend. The newly built executable lists its embedded Tauri assets before any engine or WebView opens. The verifier compares that inventory to the staged distribution, rejects additional entry points, and checks every packaged resource and both binaries by SHA-256. A later `--verify` uses the adjacent `resources.json` and does not launch the binary. This detects drift relative to the original manifest. It is not a package signature.

## Exercise the native transport

Use a disposable, configured test profile with `setup_completed: true`, `storage.backend: obrain`, an absolute `storage.obrain_path`, and `desktop.http_enabled: false`. Use the password account of that profile. Do not select a migration or point the app at a base already open in another process. Use a clean test account or VM without storage overrides. Start from a terminal with the profile selected.

```sh
export PO_LEPTOS_DESKTOP_CONFIG="$HOME/po-leptos-test/config.yaml"
# Linux, after installing the test package in the VM
po-leptos-desktop
# macOS, from the unsigned local bundle
"$HOME"/po-leptos-build/*.app/Contents/MacOS/po-leptos-desktop
```

Check that the window reaches password sign-in without opening an HTTP listener. Open a workspace, create a note, observe the connected indicator and reopen the saved note after quitting and relaunching the app. A successful asset check alone does not establish a working WebView, authentication, event delivery or persistence. Record the platform and native checks separately from the browser E2E results.

## Read saved preferences

Sign in as the local administrator and open Settings. The desktop section shows the HTTP port, HTTP exposure, the saved automatic update choices and whether the CLI has a custom location or PATH. These values come from the selected test configuration at startup. The profile accessor returns only a number and booleans. It never returns file paths, URLs or credentials. The app does not search for an earlier installation or write these choices back. Automatic updates remain off in this build. A browser without the native adapter has no desktop section.

The Linux qualification job creates synthetic settings in a temporary profile. It reads them from the WebView before and after creating a workspace, checks that the section has no editable controls, and compares the configuration byte for byte after the session closes.

## Upgrade a disposable installation on Apple Silicon

The macOS workflow checks SHA-256 digests for the published v0.0.21 ARM64 app, Neo4j Community 5.26.31 and Meilisearch 1.34.3. It runs the historical executable with a fresh home directory, synthetic password account, loopback HTTP exposure and disposable local services. It writes the upgrade fixture through that app and checks the graph, note links, filters, pages and search results. The candidate CLI performs the verified migration, edits the data and reads the reference list from Obrain.

After stopping both services, the test keeps the original bundle and settings, replaces the staged app at the same path and launches the replacement twice. A copy of the test profile selects the existing Obrain base and disables HTTP. Only the CI build made with `build.py --macos-probe` contains the WKWebView driver. It signs in through the UI, checks saved settings and the native connection, compares rendered note IDs, order, titles and previews with the reference, writes a workspace and checks it after relaunch. On both launches it opens one note written on the legacy store and one written on Obrain. For each note it checks the displayed project, plan and task IDs against the write manifest. From the second note it follows the plan, task and decision links, checking the step, rationale and alternative along the way. A separate CLI process verifies the persisted data again.

The fixture requires a disposable GitHub-hosted macOS runner. A temporary home alone cannot isolate all macOS account services. The test compares the synthetic root account identifier, email and root flag on v0.0.21, after migration and after reopening. It verifies both the unchanged original profile and the copied configuration, permitting only the three Obrain selection fields and disabling the desktop HTTP listener.

The test covers a staged replacement and an explicit profile copy. The bundle ID is separate. This does not exercise Finder drag-and-drop, a distribution signature, the updater, Keychain migration, existing WebKit cookies or a personal profile. The workflow publishes no bundle or credentials. The portable tests in `macos_upgrade_test.py` check fixture isolation and packaging guards only.
