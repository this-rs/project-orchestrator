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
| `/settings` | `/next/settings` | #1616 personal model settings and server delegation limit; the address of the server for a phone, with the code to scan. Native desktop preferences remain outside scope. |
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
| `deployments` | Deployments | Project environments and latest deployment. Execution remains unverified. |
| `plans`, `plans/:planId` | Plans, Plan | #1614 checked a migrated plan description and task link. |
| `plans/:planId/runner` | Runner | At the level of React. The tasks of the plan wave by wave, in the order where they would be done even before anything runs; the run that the address names, or the last one. For each task: where it is, who does it and the last thing that they do or write, live (`/ws/run/{id}`), how long, how much, its conversation over the page, every time that it was tried with its files, commits and tools, and why it failed. Starting, from there or from the plan: who does it, with which model, for how much, in dollars or in tokens where nothing has a price. Stopping, forcing it, changing the budget, trying a task again, the runs before. Not in React: what an assistant does now, why a task failed, a task that a run did not reach told apart from one that failed. Not there: the tree of the conversations of a run as a view of its own; each conversation has its own. |
| `tasks`, `tasks/:taskId` | Tasks, Task | #1614 checked a migrated step and decision link. Board interactions need separate coverage. |
| `notes`, `notes/:noteId` | Notes, Note | #1614 checked the ordered list, three details and absence of deleted IDs. Separate loss tests cover pagination, search, filters, stale responses and restart. |
| `decisions`, `decisions/:decisionId` | Decisions, Decision | #1614 checked a migrated link. Separate loss tests exercised creation and deletion. |
| `code` | Code | Workspace search over paths and signatures. Full editor behavior remains unverified. |
| `skills`, `skills/:id` | Skills, Skill | At the level of React, and in its place in the menu. The skills of every project of the workspace, page by page, by status, project and words; writing, importing from a file, looking for them among the notes; what the projects show to each other. One skill: what is measured of it, its health, its members, its triggers, its template, asking it as an agent would, exporting. A choice of status offers only where one can go, and archiving, which has no way back, asks first. Missing on both sides: adding a member from there. |
| `personas`, `personas/:id` | Personas, Persona | At the level of React. Those of every project of the workspace and those of none in one request, by status, with what each knows best; several deleted together. One persona: how it does, how it works, what it is told, all that it is linked to by its name. Made of nothing, of a function, of files, or of a group that the analysis of the code found. Not there: the coverage and the freshness that React shows, which nothing measures. |
| `feature-graphs`, `feature-graphs/:id` | FeatureGraphs, FeatureGraph | At the level of React. Those of every project of the workspace, page by page, by project, words and order; an empty one, or one that a function begins. One feature: gone round in 3D, by the files where it is written or by what calls what; how much it stands alone; its entities by role, file or kind, each with what the code says of it, that one can add and take out; the features that share its code. Not in React: the 3D, the measures, the shared code, taking an entity out. |
| `protocols`, `protocols/:protocolId` | Protocols, Protocol | At the level of React. Those of every project of the workspace and those of none in one request, by project, category and words, with what each is made of, when it starts and how it went last; the last runs of all of them; those that start by themselves, that one can run now. One protocol: its states as a diagram that the server draws, over which the run that is followed shows where it went and where it is, live; its states, its transitions and their conditions; its runs, on a line of time too, with those that a run waits for and the one that waits for it; stopping one. Written as steps one after the other, renamed, deleted; what makes it start is chosen there, which React cannot do. Not there: the status and the tags that React shows and filters by, which the server never had. Missing on both sides: editing the states and the transitions by hand. |
| `rfcs`, `rfcs/:rfcId` | Proposals, Proposal | Content and status transitions. |
| `projects/:projectSlug/intelligence` | Intelligence | #1616 project membership check and code, knowledge, neural and skill summaries. |
| `projects/:projectSlug/intelligence/graph` | Graph | #1616 filterable nodes and edges. Requests `limit=20000` and rejects missing endpoints. Test truncation on large projects. |
| `projects/:projectSlug/intelligence/vector-space` | Vectors | #1616 two-dimensional projection and synapses. Three-dimensional interactions remain unverified. |
| `activity` | Activity | At the level of React, and what its Today shows of the same things. Who waits for an answer, oldest first, answered from there: what an assistant wants to do, allowed once or refused, and what it asks, by one of its choices or in one's own words. What stopped: why, what is left to do, taking it up again, and the requests whose conversation ended. What works: the plans with their tasks and who does each, the protocols, the conversations, each opened from there. What is only to be read. The journal of all that happens, live, by kind and words, taken up again where it was after a cut. Not in React: names where an event gives none, the same thing repeated told once. |
| `chat/:sessionId`, `chat/:sessionId/timeline` | Conversation | Followed as it happens (`/ws/chat/{id}`): the words of the answer, the tools with what they were given and gave, what a sub-agent does, reasoning, permissions and questions with their answers, the messages that wait, stopping, renaming, deleting. The history is read from its end, a page at a time. Missing: attachments and references in the composer, the choice of a model, an effort or a permission mode, the background tasks one by one, drawings (`viz_block`), the timeline as a view of its own. |
| `pipelines` | Automation | At the level of React, and in its place in the menu. The runs of every plan of the workspace: those that go on first, then by day, by state and words; what they come to and what was spent, stopping one from its row, thirty more each time that one asks. The plans that wait to be started, each started from there. Not in React: the words are looked for among all the runs and not among those that were read, and a plan that is under way is not offered again. |
| `triggers` | Triggers | At the level of React, and in its place in the menu. The triggers that can start something in the workspace, on and off, by kind, project and words; what each waits for, what it asks of the event, how long it rests, and the protocol that it starts; turning one on or off, and removing it. Not in React: writing one and writing it again, with the states that the thing can come to, and saying that the protocol of one is gone. |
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

An unlinked note can receive a background project anchor. Earlier v0.0.21 runs differed in their count of `LINKED_TO` edges. These totals alone cannot show whether a particular link survived. The [driver](../../tests/parite/upgrade.py) now writes plan and task links explicitly. It compares all 28 target pairs before changes and 29 after changes, including two dual-target notes, by entity type and UUID with multiplicity. The [browser](../../e2e/upgrade.cjs) compares the graph of active notes to this same independent manifest. The note awaiting review belongs in the detail and list checks only.

In an isolated directory the driver kills its own candidate while bytes are present in the staging copy, before the completion marker. Opening the unfinished store directly must fail. A configured migration must still serve the original database. The test stops all PO processes, preserves the partial directory under a separate name and retries the copy. The harness must fail if it misses the interruption window. This does not model power failure of the underlying storage.

[Profile continuity](../../e2e/profile.cjs) starts Chromium with a clean temporary profile and signs in on the released server. The browser exits. With the old services disconnected it reopens the bookmarked task on the candidate without another password submission. A second page opens the migrated notes. The [relay](../../e2e/ws-gate.cjs) drops the historical note update and checks that its old text remains until the real server checkpoint. An injected signal, a reload or a reconnect invalidates the run. The updated text must survive the return.

After a return, tests cross the old and new database pairs. The correct Neo4j with an old nonempty search service must fail as well. A new return receipt records index creation times, which can survive a restore of the same generation. It cannot certify every later document. Earlier receipts lack this field and require independent search verification.

## Before changing the release default

1. Compare rendered records and mutations with the authenticated API after loss, reconnect and restart. Include all writes and mixed clients on the same revision.
2. Exercise provider policy, OAuth callback, vault permissions, populated pipelines, active runners, form mutations and document parsers. Keep the saved provider secrets outside the browser.
3. Test interruption during return. Qualify first installation, native upgrades, reverse proxies and additional browser engines independently. Apply [the migration gates](GATES.md) to a representative isolated copy before any rollout.

See the [upgrade workflow](../../.github/workflows/upgrade.yml), [standalone checks](../../e2e/leptos.cjs) and [loss scenarios](../../e2e/convergence.cjs) for reproduction.
