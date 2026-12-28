# Qualifying the standalone Obrain and Leptos candidate

Use the upgrade workflow on an unmerged branch. All launchers create disposable databases and homes. Keep the two legacy releases and the two React checkouts outside the candidate directory. The old UI serves as a compatibility witness in separate jobs. The standalone package contains the native server, MCP binary, launcher and one Leptos distribution.

## Audit a completed run

1. Check the requested commit and job conclusions. The workflow retains partial files on failure for diagnostics. An uploaded archive alone cannot establish a pass.
2. Extract `upgrade-v20-results` and `upgrade-v21-results` from the **same run** into a new directory. Run `python3 e2e/verify_roundtrip.py DIRECTORY`. Both versions must pass. This checks the progression of the manifests and raw search indexes as well as the loss series. It cross-checks the project, task and decision IDs, both migration markers, the loss targets, the rendered note IDs and the old bookmarks. Each release must reject 22 damaged copies, including a different account and a missing identity check. Only for earlier reports such as 292b2a21, supply `--pre-identity` to run the 20 checks possible without the account evidence. The reported identity check then stays null. All mutations stay in memory.
3. Inspect `leptos-archive.json`, `leptos-loss.json` and `leptos-objectives-loss.json`. Check the packaged assets twice, the full workload with no skipped cases and the per-tab ordered pagination and filter observations. The `verified-writes` archive contains the independent legacy comparison, including the mixed loss series.
4. Require the separate `native-receiver-lag` artifact and successful native test. See [the transport scenarios](convergence.md) for what is dropped at each layer. Compare the three rounds and both views separately.

The root account uses a synthetic email and a fresh password. Each authenticated process checks the derived UUID, email and root flag. The migrated Chromium profile must recover the same account with no new login. No identity data is exported in the evidence. This does not cover OIDC or other accounts.

The public-release fixture checks a stopped copy, fallback to the original pair of services, re-opening Obrain without those services, subsequent mutations, retained browser state, explicit return into a clean pair and a final read using the original executable. The last manifest must include the post-upgrade mutations. A stale copy of the pre-upgrade stores cannot satisfy that requirement. The fixture checks the direct Meilisearch note documents in addition to the API projection.

## Remove React from a running test installation

With the UI checkout at `b971bbb124e5dbf96ac4453e94afaa2111bcd581` built under `react-continuity`, run this after the paired loss test.

```bash
python3 e2e/launch.py --retire-react --react react-continuity/dist \
  --binary "$out/orchestrator" --next "$out/dist/next" node e2e/retire-react.cjs
```

The same Obrain binary initially serves the pinned React client alongside Leptos, then restarts twice with only the Leptos distribution. The launcher renames its own temporary directory of symbolic links. Both external build directories stay intact. The browser keeps the same origin and context with default cache behavior. Check the original bookmark, automatic session renewal, the rendered note, the actual former script URLs returning 404 and persistence of a subsequent write. This isolates UI replacement from the separate database upgrade fixtures.

The human note starts at critical importance so startup maintenance cannot promote it. The complete rows and revision must survive each restart unchanged. Only the explicit edit may change the revision. The companion Rust test `snapshot_revision_distinguishes_reopen_from_promotion` covers the normal case in which a medium-importance human note acquires a new history entry.

## Exercise an isolated Linux image

After the archive check, run `bash scripts/check-obrain-image.sh "$RUNNER_TEMP/candidate"` on the disposable Linux CI runner with the local Docker daemon and the test browser installed. Compare `archive_sha256` in the archive and image reports. The test image contains the exact CLI, MCP server and Leptos files plus their Linux loaders and shared libraries. Docker builds locally without a registry push. The server sees a read-only filesystem with explicit mounts for the temporary profile, home, database and test project. The browser reads the packaged assets twice, writes a workspace, pages through the list and reopens the data. This scratch image tests the built package on the same host architecture. The published multi-platform image uses a separate build.

## Reproduce the additional controls

Use the Chromium and Playwright setup in [convergence.md](convergence.md). Run from the repository root with a fresh destination and the pinned Rust and Trunk tools.

```bash
set -euo pipefail
out=$(mktemp -d)/candidate
bash scripts/build-obrain-leptos.sh "$out" debug
for name in relations registry-upgrade policy-upgrade routing-upgrade \
            provider-checks-upgrade search-settings-upgrade code-analysis-upgrade upkeep-upgrade \
            chat-policy-upgrade federation-upgrade hooks-upgrade
do
  python3 e2e/launch.py --leptos-only --binary "$out/orchestrator" \
    --next "$out/dist/next" node "e2e/$name.cjs"
done
python3 e2e/launch.py --leptos-only --control-project --binary "$out/orchestrator" \
  --next "$out/dist/next" node e2e/sharing-upgrade.cjs
PO_TEST_CHAT=1 python3 e2e/launch.py --leptos-only --binary "$out/orchestrator" \
  --next "$out/dist/next" node e2e/session-upgrade.cjs
PO_TEST_SEMANTIC=1 PO_TEST_DELAY_EMBEDDINGS=1 \
  python3 e2e/launch.py --leptos-only --binary "$out/orchestrator" \
    --next "$out/dist/next" node e2e/backfill-upgrade.cjs
```

| Surface | Required evidence | Scope |
|---|---|---|
| Commit registration | Exact metadata, no file sync, one link to the task, two reopens | Existing hashes update PO metadata. Git history stays untouched. |
| Registry | Publish, import, reject duplicate, retain the link after reopen | Only local packages with the skip strategy. A missing package cannot trigger a remote lookup when `local_only` is set. |
| Roles, aliases and model policy | Re-read the full documents, preserve unrelated projects, detect an overlapping edit | A preflight read can detect an existing conflict. Concurrent writes after that read still require server-side versioning. |
| Routing | Global and project scopes, inheritance after clearing an override, legacy values | Separate from changing the provider of an active chat. |
| Sharing | Delayed membership lookup, local policy and consent, signed tombstone and event, isolated control project | Sharing stays disabled. No peer receives a note. |
| Maintenance | Outcome of each step, derived records, graph and readback after restart | Only synthetic source files and notes. A bootstrap can report partial failures even on HTTP 200. |
| Vector and synapse jobs | Seed without a provider, enable loopback vectors on restart, verify search and graph after completion and another restart | Checks storage and indexing using deterministic vectors. The cancellation guard compares the requested start time while holding the job lock. |
| Search and neural routing | Persistent engine registration and reset of process-local routing | No real search service or secret is required. |
| Thread routing | Change mode twice, send a follow-up to a second loopback provider, inspect the received history and reopen the same thread | Only the explicit switch forwards the message. The two test providers use different local origins. |
| Interrupt a turn | Hold the third response until the browser has clicked Stop and the stored result confirms interruption. Then release the response and compare the history and screen before and after reload. | Only a generated marker in a disposable local conversation can hold the test provider. |
| Provider edits | Submit the Leptos PATCH, restart, rename the same instance via the historical PUT and restart again. Compare every stored field, the rendered label, roles, pool and consent state. | The PUT uses an HTTP client. The mock provider must receive no generation request. |
| Chat defaults | Check effective defaults, tool lists and persisted settings twice | The form re-reads current values. Persistence is checked separately in a disposable configuration. |
| Federation | Register a local streamable HTTP server, check the exact handshake and read back its identity | No credentials, tool calls or automatic reconnect from the form. |
| Retired hooks | Check inert fixture files and permissions after visiting the project and after restart | Preserve the retired route's absence from the UI. No hook is installed. |
| Provider checks | No generation during preview, local tool-capability responses, unrelated settings unchanged | A disposable loopback provider only. |

These checks cover specific commands and public fixtures. They leave production data, actual provider credentials, external peers, package signing, the updater and the standard release pipeline untouched. Do not treat them as certification of a private installation or of all historical UI actions.
