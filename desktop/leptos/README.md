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
