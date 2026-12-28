# React links and Leptos migration coverage

This inventory compares the React [router](https://github.com/this-rs/project-orchestrator-frontend/blob/b971bbb124e5dbf96ac4453e94afaa2111bcd581/src/App.tsx) and [entity paths](https://github.com/this-rs/project-orchestrator-frontend/blob/b971bbb124e5dbf96ac4453e94afaa2111bcd581/src/refs/entityRoutes.ts) at `b971bbb1` with the [server redirects](../../src/api/screens.rs), [Leptos router](../../front/src/app.rs), [navigation](../../front/src/nav.rs) and [views](../../front/src/pages). It covers configured web servers.

React defines **43 named workspace paths** after expanding `ENTITY_PATH`. The index, wildcards, nine application paths and eight legacy aliases are counted separately. At `ad0849eb` (#1615), Leptos registers views for 40 of the 43 paths after normalizing parameter names. At `e1d2c1d4` (#1616), Leptos also registers all three intelligence paths. A matching route establishes only that the router names a view. Screen behavior, permissions, saved state and recovery after lost events each need separate evidence.

## Application entry points and aliases

With both frontends installed, mixed mode keeps React on the original paths and Leptos under `/next/`. The table describes standalone Leptos mode, selected by `--leptos-only` or by installing only `dist/next/index.html` and its assets. Redirects preserve query strings. Entries marked #1616 are outside the successful #1614 browser run.

| React address | Standalone destination | Behavior and limits |
| --- | --- | --- |
| `/` | `/next/` | Opens the workspace picker after sign-in. React opened global Today. Checked in #1614. |
| `/login`, `/workspace-selector` | `/next/` | Session state selects login or the picker. #1614 exercised password sign-in. |
| `/auth/callback` | Original address | Serves the Leptos shell in place, keeping the provider code in the browser URL. A live OAuth flow remains unverified. |
| `/setup` | `/next/` | A configured server redirects to the picker. On an unconfigured server Leptos shows the operator instructions and can recheck setup status. [First boot](../../e2e/firstboot.cjs) tests that the browser cannot write configuration. The native wizard is separate. |
| `/today` | `/next/?open=today` | Select a workspace to open its day plan. The former global view spans workspaces. |
| `/settings` | `/next/settings` | #1616 personal model settings and server delegation limit. Native desktop preferences remain outside scope. |
| `/providers` | `/next/providers` | #1616 provider instances and server roles. Verify consent and project policy separately. |
| `/vault` | `/next/vault` | #1616 status, metadata and lock action. Unlocking and access to secret values stay with the native vault. |
| `/workspaces` | `/next/` | Opens the picker. React could open projects in the last workspace. |
| `/workspaces/:slug` | `/next/workspace/:slug/overview` | Uses the supplied slug. The React legacy redirect relied on stored workspace state. |
| `/projects`, `/plans`, `/tasks`, `/notes`, `/milestones`, `/code` | `/next/?open=<section>` | The user chooses a workspace before opening that section. #1614 checked the `/plans` redirect. |
| `/workspace/:slug` | `/next/workspace/:slug/overview` | React selected Today. #1614 checked Overview. The direct Leptos index `/next/workspace/:slug` selects Decisions. |

## What `/next/` offers while both clients are installed

The menu of the screens in Leptos leads to React for all that is not at its level of detail yet: `Concept::is_here` (`front/src/nav.rs`) is the list. The other views below are reached there by their address, and by the menu of the standalone package only. A view joins that list when it does what React's does.

## Workspace paths

Read each suffix under `/workspace/:slug/` in React and `/next/workspace/:slug/` in Leptos. Component names identify implementations. Unless a row cites a successful job, it describes source inspection or a proposed check. The evidence section separates successful steps from failing ones.

| React suffix | Leptos view | Coverage and remaining work |
| --- | --- | --- |
| `overview` | Overview | #1614 opened the migrated workspace and checked its project link. A separate fixture verified a persisted edit. |
| `projects`, `projects/:projectSlug` | Projects, Project | Software and work project forms. Verify create and edit in each mode. |
| `milestones`, `milestones/:milestoneId` | Objectives, ObjectiveOfWorkspace | Workspace objective status and plan links. |
| `project-milestones/:milestoneId` | ObjectiveOfProject | Project milestones use a separate API. |
| `today` | Today | The day of the account in the order one wants, what is in progress, the next task of each plan in progress, what is blocked and by what, the other tasks page by page. Reads cost what the day holds, not what the workspace does. Missing from React's page: live agents, plans to launch, charts, the ask bar. |
| `trajectory` | Trajectory | Plan progress timeline. #1615 checks rendering. Analytics remain unverified. |
| `architecture` | Architecture | Language and module counts, orphan detection. |
| `documents` | Documents | Upload, download and deletion. Available parsers depend on binary features. |
| `deployments` | Deployments | Create and edit project environments and recent deployment records. No execution command. |
| `plans`, `plans/:planId` | Plans, Plan | #1614 checked a migrated plan description and task link. |
| `plans/:planId/runner` | Runner | The last 200 runs of the plan, read from the plan itself. Missing: starting, stopping and following one. |
| `tasks`, `tasks/:taskId` | Tasks, Task | #1614 checked a migrated step and decision link. Board interactions need separate coverage. |
| `notes`, `notes/:noteId` | Notes, Note | #1614 checked the ordered list, three details and absence of deleted IDs. Separate loss tests cover pagination, search, filters, stale responses and restart. |
| `decisions`, `decisions/:decisionId` | Decisions, Decision | #1614 checked a migrated link. Separate loss tests exercised creation and deletion. |
| `code` | Code | Workspace search over paths and signatures. Full editor behavior remains unverified. |
| `skills`, `skills/:id` | Skills, Skill | The catalogue scopes creation and edits by project slug. It links to `skills/manage` for imports and registry operations and to `skills/explore` for the extended list, which filters by project UUID, status and search text. The editor links to `skills/explore/:id` for metrics, health, members, triggers, templates, activation and export. Neither client adds members from this view. The [catalogue test](../../e2e/catalog.cjs) compares the two views before and after reopening Obrain. |
| `personas`, `personas/:id` | Personas, Persona | Global and project filtering. |
| `feature-graphs`, `feature-graphs/:id` | FeatureGraphs, FeatureGraph | Graph details and entity inclusion. Visual editing remains unverified. |
| `protocols`, `protocols/:protocolId` | Protocols, Protocol | Basic edits and initial transition. Full state machine editing remains unverified. |
| `rfcs`, `rfcs/:rfcId` | Proposals, Proposal | Content and status transitions. |
| `projects/:projectSlug/intelligence` | Intelligence | #1616 project membership check and code, knowledge, neural and skill summaries. |
| `projects/:projectSlug/intelligence/graph` | Graph | #1616 filterable nodes and edges. Requests `limit=20000` and rejects missing endpoints. Test truncation on large projects. |
| `projects/:projectSlug/intelligence/vector-space` | Vectors | #1616 two-dimensional projection and synapses. Three-dimensional interactions remain unverified. |
| `activity` | Activity | The conversations of the workspace, and the first message of another one. Missing: search, filters, the tree of the sub-agents, the choice of a project, a model or a place. |
| `chat/:sessionId`, `chat/:sessionId/timeline` | Conversation | Followed as it happens (`/ws/chat/{id}`): the words of the answer, the tools with what they were given and gave, what a sub-agent does, reasoning, permissions and questions with their answers, the messages that wait, stopping, renaming, deleting. The history is read from its end, a page at a time. Missing: attachments and references in the composer, the choice of a model, an effort or a permission mode, the background tasks one by one, drawings (`viz_block`), the timeline as a view of its own. |
| `pipelines` | Automation | Paged workspace runs. #1615 covers an empty list. |
| `triggers` | Triggers | Project enable and disable controls. Rule editing remains unverified. |
| `sharing` | Sharing | Project status and policy. Publication and retraction remain unverified. |
| `neural-routing` | NeuralRouting | Instance status and toggle. #1615 checks the displayed mode only. |
| `mcp-federation` | McpFederation | Server list. Connector registration and tool invocation remain unverified. |
| `admin` | Admin | Project sync and watch controls, embeddings and synapse backfill status. #1615 checks idle state. |

Leptos also accepts `activity/:id` and `chat` inside a workspace. React's two wildcard handlers are excluded from the count. Leptos uses `Elsewhere` for unmatched client routes. Unknown standalone server paths can return 404. Receiving a redirect or HTML alone does not demonstrate a working screen.

## Evidence at the tested revisions

- [#1613, `953b329a`](https://github.com/this-rs/project-orchestrator/actions/runs/52029820714/job/160873304338) **passed** ([results](https://github.com/this-rs/project-orchestrator/actions/runs/52029820714/artifacts/17944317115)). The checksum-verified v0.0.21 Linux release populated isolated Neo4j and Meilisearch services. Migration imported 74 nodes and 72 relationships. Authenticated API checks covered membership, plan, task, step, decision, 27 paged and filtered notes, detail, deletion and search. After changes, deletion and creation on Obrain, the test reopened Obrain without the original services, returned the data to a fresh pair and read it with v0.0.21. It checked refusal of a stale source, the wrong Neo4j instance after return and the returned Obrain store. The digest covers the expected fixture records. Runtime state such as tokens can change graph counts.
- [#1614, `7db96f89`](https://github.com/this-rs/project-orchestrator/actions/runs/52030307401/job/160874904903) **passed** ([results](https://github.com/this-rs/project-orchestrator/actions/runs/52030307401/artifacts/17944484650)). Chromium signed in after migration and reopening. Eight old links reached the picker, workspace overview, plan, task, notes list and three note details (original, edited and new). All 27 displayed rows matched API order. The return to v0.0.21 passed. Separate fresh fixtures checked a workspace edit across restart among 104 entries and repeated WebSocket losses in two Leptos tabs with 1,500 CRUD frames dropped per tab. The browser relay simulated losses. A real server checkpoint covered silent final loss. Server queue overflow is a separate test. [#1610](https://github.com/this-rs/project-orchestrator/actions/runs/52026638442/job/160863049918) covered mixed mode at `7e4d5284` with React and Leptos.
- [#1615, `ad0849eb`](https://github.com/this-rs/project-orchestrator/actions/runs/52032119020/job/160880845073) **partial**. The round trip, standalone and loss checks passed. The [catalog](../../e2e/catalog.cjs) and [activity](../../e2e/activity.cjs) scenarios passed with the real storage engine and a loopback model provider. [Operations](../../e2e/operations.cjs) failed. The row control and date matcher fix is in [`ed65c819`](https://github.com/this-rs/project-orchestrator/actions/runs/52034667911).
- [#1616](https://github.com/this-rs/project-orchestrator/pull/1616) adds the older v0.0.20 archive, [settings](../../e2e/settings.cjs) and graph checks. [#1617](https://github.com/this-rs/project-orchestrator/pull/1617) separately tests an unsigned Debian package under WebKitGTK. Neither PR builds a published release.

## What the stronger migration check requires

The v0.0.20 and v0.0.21 servers create a note before adding its first links.
The orphan sweep can run between those transactions. In [run 52102443254](https://github.com/this-rs/project-orchestrator/actions/runs/52102443254)
both sources already had a project link in addition to the requested task link.
The [fixture](../../tests/parite/upgrade.py) now declares the owning project
first on every note. The historical Neo4j MERGE converges to the same set
whether or not the sweep ran. The independent manifest requires 55 links
before changes and 56 afterwards. It checks the exact type and UUID with
multiplicity on every detail, including the note awaiting review. Missing,
foreign or duplicate project links fail. The [drawing](../../e2e/upgrade.cjs)
covers active notes and edges between vertices. A project that only scopes the
drawing has no rendered vertex. Its links are still mandatory on the API.

In an isolated directory the driver kills its own candidate while bytes are present in the staging copy, before the completion marker. Opening the unfinished store directly must fail. A configured migration must still serve the original database. The test stops all PO processes, preserves the partial directory under a separate name and retries the copy. The harness must fail if it misses the interruption window. This does not model power failure of the underlying storage.

[Profile continuity](../../e2e/profile.cjs) starts Chromium with a clean temporary profile and signs in on the released server. The browser exits. With the old services disconnected it reopens the bookmarked task on the candidate without another password submission. A second page opens the migrated notes. The [relay](../../e2e/ws-gate.cjs) drops three pairs of updates as described below. An injected signal, a reload or a reconnect invalidates the run. Both final titles must survive the return.

After a return, tests cross the old and new database pairs. The correct Neo4j with an old nonempty search service must fail as well. A new return receipt records index creation times, which can survive a restore of the same generation. It cannot certify every later document. Earlier receipts lack this field and require independent search verification.

## Before changing the release default

1. Compare rendered records and mutations with the authenticated API after loss, reconnect and restart. Include all writes and mixed clients on the same revision.
2. Exercise provider policy, OAuth callback, vault permissions, populated pipelines, active runners, form mutations and document parsers. Keep the saved provider secrets outside the browser.
3. Test interruption during return. Qualify first installation, native upgrades, reverse proxies and additional browser engines independently. Apply [the migration gates](GATES.md) to a representative isolated copy before any rollout.

See the [upgrade workflow](../../.github/workflows/upgrade.yml), [standalone checks](../../e2e/leptos.cjs) and [loss scenarios](../../e2e/convergence.cjs) for reproduction.

## Qualification with the write forms

The standalone package still contains only Leptos. The workspace menu opens
`manage` for component and resource changes. The catalog and trigger views link
to `skills/manage`, `personas/manage`, `feature-graphs/manage`, `protocols/manage`
and `triggers/manage`. These paths precede ID routes. Existing bookmarks keep
the summary, list or detail view. All paths here are workspace-relative.

The upgrade job uses two independent external checkouts for comparisons.
[The write fixture](../../e2e/forms.md) uses the historical form client at
`b7c2480c`. [The loss fixture](../../e2e/convergence.md) uses the client with
continuity support at `b971bbb1`. The two histories diverged. Both are served
only in disposable mixed-mode roots. Neither checkout is an application
dependency or included in the candidate.

The upgrade oracle checks three separate loss windows after the old Chromium
profile resumes. Each window drops the events for two concurrent patches,
one on a migrated note and one on a new Obrain note. Before release, both
rendered titles must still be old. A new server checkpoint must precede the
snapshot containing both changes. Both DOM rows must converge without
navigation, a new login or a synthetic missed frame. All six expected writes
are reflected in the final state checked on return to the original binary.
The separate objective test combines search, status, scope and pagination
across a page boundary. It exercises both injected missed frames and a real
checkpoint. These browser relays drop frames after the server sent them.
They do not measure server queue capacity.

A prepared test or a route is not proof of a successful run. Check the
revision, skipped arrays, individual job steps and verified reports before
considering any change of defaults. No private database, updater or keychain
is exercised here.


## Isolated write scenarios

The [write inventory](../../e2e/write_scenarios.tsv) assigns each of the
95 historical entries to an upgrade step. Some entries share a request,
and one (W008) checks that the retired action stays inactive. Run
`python3 e2e/write_scenarios.py` from the repository root to verify the
mapping. This check alone does not count any scenario as passed. To check
the Actions results, use a single attempt from this revision with
`python3 e2e/write_scenarios.py --sha <full-head-sha> --jobs jobs.json`.
Follow the export format documented in the script. Keep the two jobs
together. A successful group of tests is not a production cutover decision.

The upgrade workflow launches each server case on a fresh instance. Read the
individual JSON files in `upgrade-v21-results` alongside the job status.
Only the migration and profile cases start on a historical release. The
following editor scenarios start on native Obrain. The environment, persona, feature, protocol, trigger and vault scenarios
restart the server twice. The note scenario restarts it three times.
The conversation case checks both directions of the link in one session.

| Historical operation | Browser action | Independent check |
| --- | --- | --- |
| [1–2](../../e2e/watch-upgrade.cjs) | Sync and start or stop file watching | Check indexed symbols in the browser after editing a disposable Rust source file. |
| [9–11 and 43–45](../../e2e/neural-upgrade.cjs) | Recompute note energy, reinforce a pair and decay synapses | The six service calls share three routes. Compare weights and archived links with a control project. |
| [12](../../e2e/activity.cjs) | Link a task, change focus to mention, unlink | Compare the forward and reverse indexes and four successive conditional writes with a loopback provider. |
| [27–30](../../e2e/environment-records.cjs) | Add and edit an environment and one history entry | Compare typed request fields, environment, record and project matrix by ID. No execution or rollout. |
| [32](../../e2e/features-upgrade.cjs) | Build feature graphs from indexed functions | Reject a foreign symbol and compare entity roles after restart. |
| [35–36](../../e2e/protocols-upgrade.cjs) | Compose a protocol and simulate matching and opposite contexts | Check both state IDs, the transition, the linked skill and activation scores. No protocol execution. |
| [46–51](../../e2e/personas-upgrade.cjs) | Create manually and from code, import, edit and remove file and function links | Inspect the graph, note copy, untouched links and both project scopes. |
| [63](../../e2e/w063.cjs) | Submit a diagnostic on a separate [test page](../../front/examples/w063.rs) | In-memory response for a reserved synthetic name only. Check both rendered labels and the unchanged catalogue. No remote connection. |
| [72–73](../../e2e/rfc-upgrade.cjs) | Create and edit proposals, transition status | Read note tags before the RFC endpoint can repair them. Check scope and sections. |
| [76](../../e2e/plan-run-upgrade.cjs) | Confirm one run on a completed plan | Check the 202 response, the identifier, both limits and the reopened history. No agent runs. |
| [87–88](../../e2e/triggers-upgrade.cjs) | Add and edit a disabled trigger with a project scope | Inspect the persisted configuration and filter by project. No scheduled action. |
| [89](../../e2e/vault-upgrade.cjs) | Read metadata and lock the disposable local vault | This shipped page only refreshes and locks. Its test fixture manages temporary records via HTTP. A separate [Leptos test page](../../front/examples/w089.rs) drives all four historical intents through the [native management router](../../tests/vault_w089.rs), with two vault reopens. It does not enable these forms in the shipped page. |

The standalone candidate contains only `dist/next`. The external comparison
clients and the macOS test probe must stay out of distributed packages. A
green test on the candidate does not qualify the signed release workflow,
automatic updates, production databases or a user's Keychain.


## Independent reads

The [upgrade fixture](../../tests/parite/upgrade.py) fetches the raw notes
index from each ephemeral Meilisearch service. The normal search API joins
its hits with the graph and can hide a stale document. The test compares
all IDs, project IDs, types, tags, contents and statuses in that index. Its
`observed_sha256` hashes these fields. The different `verified_sha256` in
other steps fingerprints the reference fixture after the assertions pass.

[The archive check](../../scripts/check_standalone.py) compares the isolated
candidate against a new local tarball. It verifies the projected Leptos
files byte by byte over HTTP before and after restart, including old paths
and missing assets. It rejects a second index, extra loaders and duplicate
or altered entries. This does not inspect OCI layers or the signed installer.
The workflow keeps the evidence and never publishes the test archive.


## Starting the Linux standalone package

Extract into an empty, versioned directory, keeping the old installation in
place. The package's `serve-leptos` launcher selects its own absolute
`dist` directory and leaves the working directory intact for configuration
and data. A leftover root SPA, a second directory in `dist`, or a symlink
at the entry point causes startup to fail without deleting anything.
Run database conversion and recovery separately. The launcher never chooses
a database, authorizes a cutover or modifies a service definition.

The ordinary `orchestrator serve` command still supports explicit mixed or
API-only installations. Do not copy the candidate over the contents of a
legacy installation. The [first boot case](../../e2e/firstboot.cjs)
starts from an older working directory with conflicting environment and YAML
settings and checks the byte content served by the packaged launcher.

## Receiver saturation

The [native harness](../../src/modules/live/tests/browser_lag.rs) opens one
Obrain store for graph and search and serves the same Axum router on two
loopback listeners. It stops polling only the browser listener. The second
listener handles six parallel note writes. A witness receiver checks their
IDs on the native bus. 1,500 unrelated plan notifications displace those
changes from the 1,024-entry channel before the browser listener resumes.

[Chromium](../../e2e/server-lag.cjs) observes frames on the existing sockets.
No proxy, synthetic loss frame or production test endpoint is involved.
Each of three rounds requires a server loss notification in each tab, zero
note frames, a fresh snapshot after the loss and exact ordered rows at the
previously requested depth. Test setup uses a temporary account, a fixture
configuration and the compiled Leptos distribution. This exercises the
receiver path independently of the release binary tests. Run the named
ignored test explicitly as in the `persistence` job in `upgrade.yml`.
