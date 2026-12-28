# WebSocket recovery on native Obrain

The test launches Chromium on the two applications served by one Project Orchestrator process. The React notes list and detail run at `/workspace/<slug>/notes` and the Leptos equivalents at `/next/workspace/<slug>/notes`. They share the browser session. Mutations come from independent authenticated HTTP requests.

The notes test uses a software project without a checkout. At creation and every reopen, the launcher checks its identity and the absence of watched paths and projects. This avoids starting source-based skill discovery alongside maintenance. The background heartbeat still runs. Every returned note must match a confirmed write, including the complete unfiltered list. The separate watcher scenario continues to use a real source directory.

## Revisions to run together

- [Project Orchestrator #1610](https://github.com/this-rs/project-orchestrator/pull/1610) carries the server, Leptos application and this suite.
- [this #605](https://github.com/this-rs/this/pull/605) provides the shared primitives. Both PO manifests pin commit `eb7e21d0cc28105f6d80700b22bf06560368bad7`.
- [React #510](https://github.com/this-rs/project-orchestrator-frontend/pull/510) supplies the compatibility client at `b971bbb124e5dbf96ac4453e94afaa2111bcd581`.

## Run locally

Use a checkout of the React commit above in `../project-orchestrator-frontend`. Install Rust, the wasm32 target, Trunk, Node 24, Python 3 and Playwright with Chromium. From the PO checkout, build all three programs.

```sh
cargo build --locked --no-default-features --features obrain-backend --bin orchestrator
(cd front && trunk build --release)
(cd ../project-orchestrator-frontend && npm ci && npm run build)
```

A separate npm prefix keeps Playwright out of the application lockfiles. The test needs `page.routeWebSocket`.

```sh
tools="$(mktemp -d)"
npm install --prefix "$tools" --no-save playwright@1.62.1
"$tools/node_modules/.bin/playwright" install chromium
export NODE_PATH="$tools/node_modules"
PO_TEST_SEMANTIC=1 python3 e2e/launch.py --without-checkout node e2e/convergence.cjs > convergence.json
```

Use `PO_CHROMIUM=/absolute/path/to/chromium` for an existing browser. The launcher's `--binary`, `--react` and `--next` options precede `node` and override the built executable and asset directories. The launcher creates a temporary database, test account, workspace and project, and checks the native backend and both HTML entry points before running the browser. The restart opens the same database with creation disabled. The test refuses non-loopback origins and a nonempty notes fixture. It only deletes IDs it created. Use the launcher with a disposable database.

The browser suite uses real PO business APIs, real WebSocket connections and native Obrain. It supplies no mock note, decision, workspace, search or list data. The relay controls delivery and the one transient HTTP failure on each list. The optional embedding service is a deterministic test provider from `tests/parite/vecteurs_d_essai.py`.

To force actual loss in the native broadcast queue, run the companion Rust test from PO.

```sh
cargo test --locked --no-default-features --features mock-store --lib filtered_stream_survives_three_overflows_beside_a_legacy_reader
```

Its three synchronous waves of 1,500 events overflow the real broadcast receiver. It checks the server-generated `missed` message and the next filtered write on both the legacy and opt-in sockets. It does not involve a browser. The browser test controls downstream loss separately so that the affected screens and the exact missing operation are reproducible.

The default burst is 1,500 real PATCH requests with eight concurrent workers and a GET to confirm each write. Increase it with `PO_TEST_BURST` or set it to `0` for development. `PO_TEST_TIMEOUT_MS` defaults to 45,000 per convergence assertion. `PO_TEST_SEMANTIC=1` starts the repository's deterministic vector fixture and tests the search endpoint and native index. It does not evaluate model quality. Disabled tests are listed under `skipped`. Require exit code 0, the full workload and an empty `skipped` for a complete run.

## Native receiver overflow with two live Chromium tabs

Use the Playwright prefix above. Only the Rust client is needed. From the repository root, with Trunk, Chromium and the WebAssembly target installed, run

```sh
lab=$(mktemp -d)
(cd front && trunk build --locked --release --dist "$lab/dist/next")
PO_LAG_DIST="$lab/dist" PO_LAG_REPORT="$lab/receiver-lag.json" \
  cargo test --locked --no-default-features --features obrain-backend --lib -- \
  --ignored chromium_recovers_after_real_receiver_lag --nocapture --test-threads=1
test -s "$lab/receiver-lag.json"
```

The test owns a temporary Obrain database and both listeners of one PO router. Chromium uses the first listener. A second listener continues processing writes while the first listener is paused. Each of three rounds creates, changes and deletes one note of each type. A separate native subscriber checks the six IDs before the test publishes 1,500 unrelated plan notifications. These notifications displace the note events in the server queue. The client observes frames through Playwright without rewriting them.

The report needs three rounds with two successful views apiece. Each view must see the server's loss marker, a different revision and the full ordered result of its own filter, with no delivered note events, reconnection or page reload. The unfiltered view must read beyond offset 100. The synthetic plan notifications in this experiment are distinct from the 1,500 persisted note updates in the relay experiment. The pause controls the schedule and measures recovery after release. It does not measure typical server load.

## Evidence and failure modes

- A separate write ledger checks all IDs, titles, bodies, types, statuses and tags against two complete, identically ordered REST scans. Each page must carry the same nonempty revision. Filter membership is computed from confirmed operations independently of the filtered response.
- Both lists load at least 150 of 260 rows. The runner compares rendered IDs in order, uniqueness, visible title, preview, tags, type, status and total. It checks the original loaded depth after recovery. Detail views must show an update and then an explicit missing state after deletion.
- The relay forwards real server traffic and validates monotonically numbered upstream frames. During a loss it withholds CRUD and checkpoints and records the target IDs. In explicit loss cases the relay emits a `missed` marker carrying the last suppressed sequence. Server-side broadcast overflow has its own test. Browser drops alone cannot prove a server queue overflow.
- In the stale-response case, the server has already produced the old page. Its delivery is delayed until the next recovery completes. In the equal-count case, the second request is held before reaching PO. A real content change makes its revision differ from the first page. With newer frames still withheld, both clients must start again at offset zero.
- For a lost final update the relay injects nothing. A real server checkpoint must advertise the missing sequence. The screen must still be stale beforehand and converge afterwards without delivered CRUD, extra markers or reconnects.
- A separate restart requires fresh authentication on both lists and preservation of the new note value. Both clients must recover automatically from an injected HTTP 503 on the first list read. The fixture also exercises Leptos filters, an obsolete filter response, exact search on the loaded rows, decisions and the workspace picker.

A green run establishes convergence for these screens after writes stop and the API becomes available again. It does not establish a bound while writes continue indefinitely, recovery of events that never reached the publisher, or parity of every page in either application.
