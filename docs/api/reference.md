# API Reference

Complete REST API documentation for Project Orchestrator.

**Base URL:** `http://localhost:8080`

**Every route** is in [`docs/parity/inventory.tsv`](../parity/inventory.tsv), which the CI compares with the code.

---

## Authentication

The API uses **JWT Bearer token authentication**. When authentication is configured, it operates on a **deny-by-default** basis: all routes require a valid JWT unless explicitly marked as public. When no `auth` section is configured the server runs in anonymous (open) mode and accepts every request.

Routes are split into two groups:

- **Public** (no auth required) -- marked with the unlocked padlock icon in this document
- **Protected** (require `Authorization: Bearer <JWT>` header) -- marked with the locked padlock icon

For detailed setup instructions (Google OAuth, JWT configuration, environment variables), see the [Authentication Guide](../guides/authentication.md).

### Route Access Summary

| Route Prefix | Access | Notes |
|--------------|--------|-------|
| `GET /health` | Public | Health check |
| `GET /api/version` | Public | Version info and feature flags |
| `GET /api/setup-status` | Public | Setup wizard status |
| `GET /api/chat/models` | Public | The models that the setup wizard offers |
| `/auth/providers` | Public | List available auth methods |
| `/auth/login` | Public | Password login |
| `/auth/register` | Public | User registration |
| `/auth/oidc`, `/auth/oidc/callback` | Public | Sign-in with a provider (Google, Okta, Keycloak...). `/auth/google`, `/auth/google/callback` are their first names |
| `/auth/oidc/native/begin`, `/auth/oidc/native/complete` | In-process transport only | Desktop sign-in through the system browser, PKCE S256, single-use state, no HTTP listener. A request that did not enter through the native IPC transport is refused with `403 native_transport_only`. `/auth/providers` reports `native` / `needs_http` on the `oidc` entry; a client registered on an `http(s)` or loopback redirect needs the explicit HTTP path (`409 unknown_profile`). |
| `/auth/refresh`, `/auth/logout` | Cookie | Another token, or the end of the session |
| `/auth/ws-ticket` | Cookie or JWT | A one-time ticket for a WebSocket |
| `/auth/me`, `/auth/mcp-tokens` | **Protected** | The account, and the tokens it gives to tools |
| `/ws/*` | Cookie or ticket | Checked before the upgrade: `401` otherwise |
| `/hooks/wake` | **Protected** | Agent webhook (same handler as `/api/wake`) |
| `POST /hooks/events/{source}/{trigger_id}` | Public (HMAC) | External event ingestion; mounted only when `ingress.enabled` (off by default) |
| `/internal/events` | **Protected** | Internal event receiver (deprecated) |
| `/api/*` | **Protected** | Every other API route requires a JWT, `/api/hooks/*` included |

### Authenticated Request Example

```bash
curl -H "Authorization: Bearer <JWT>" http://localhost:8080/api/plans
```

### When It Refuses

It answers `{"error": "..."}`, with one of these statuses:

| Status | |
|--------|---|
| `400`, `422` | What was sent cannot be read, or cannot be |
| `401`, `403` | Nobody is signed in, or it is not theirs to ask |
| `404` | Something that the request names does not exist, in its path or in what it sends. Nothing was written |
| `409` | What is there forbids it |
| `500` | The server failed: its log says why, the answer does not |

---

## Auth Routes

What each answers is in the [Authentication Guide](../guides/authentication.md#api-endpoints). None of them needs a JWT but
the last three.

| Method | Path | Says | Answers |
|--------|------|------|---------|
| `GET` | `/auth/providers` | | `{auth_required, providers: [{id, name, type, native?, native_scheme?, needs_http?}], allow_registration, has_deciding_account}` |
| `POST` | `/auth/login` | `{email, password}` | `{token, user}` and the cookie; `401`, the same for a wrong email and a wrong password |
| `POST` | `/auth/register` | `{email, password, name}` | the same; `403` unless `allow_registration`, `409` for an address that has an account |
| `GET` | `/auth/oidc` | `?origin=` | `{auth_url}`; `502` when the provider does not answer |
| `POST` | `/auth/oidc/callback` | `{code, origin?}` | `{token, user}` and the cookie; `400` code refused, `403` address not verified or not let in |
| `POST` | `/auth/oidc/native/begin` | | `{auth_url, state, expires_in}`; refusals are `{error, code}` |
| `POST` | `/auth/oidc/native/complete` | `{url}` | `{token, user}` and the cookie |
| `POST` | `/auth/refresh` | the cookie | `{token}` and another cookie; the one before is good once |
| `POST` | `/auth/logout` | the cookie | `204`, and the cookie is cleared |
| `POST` | `/auth/ws-ticket` | the cookie, or a JWT | `{ticket}`: good once, for 30 seconds |
| `GET` | `/auth/me` | | `{id, email, name, picture_url, is_root}` |
| `GET` `POST` `DELETE` | `/auth/mcp-tokens` | `{label, expiry_days?, scope?}` | those given; a new one, shown once; `{purged}`, the dead ones forgotten |
| `DELETE` | `/auth/mcp-tokens/{jti}` | | `204`: it opens nothing any more |

### Tools Called From Elsewhere

Only with `remote_mcp.enabled`; a `404` otherwise. See [the guide](../guides/authentication.md#tools-called-from-elsewhere-mcp).

| Method | Path | Sent | Answer |
|--------|------|------|--------|
| `GET` | `/.well-known/oauth-protected-resource`, `/.well-known/oauth-authorization-server` | | Where a program asks, and what it can ask for |
| `POST` | `/oauth/register` | `{client_name?, redirect_uris}` | `201 {client_id, ...}`; addresses are `https`, or this machine |
| `GET` | `/oauth/authorize` | `response_type=code`, `client_id`, `redirect_uri`, `code_challenge` (S256), `scope?`, `state?` | The page that asks a person; to the sign-in first when nobody is signed in |
| `POST` | `/oauth/authorize` | The button of the page | Back to the program, with a code or a refusal |
| `POST` | `/oauth/token` | `grant_type=authorization_code`, `code`, `redirect_uri`, `client_id`, `code_verifier` | `{access_token, token_type, expires_in, scope}` |
| `POST` | `/mcp` | One JSON-RPC message, with a JWT | Its answer; `202` for a notification |
| `DELETE` | `/mcp` | `Mcp-Session-Id` | `204`: the session is over |

---

## WebSocket Routes

Who opens one is known by the session cookie or by `?ticket=` (`POST /auth/ws-ticket`): `401` otherwise. The client then says
`ready`, and is told who it is (`auth_ok`). See the [Chat & WebSocket Guide](../guides/chat-websocket.md).

| Path | Query | What it tells |
|------|-------|---------------|
| `/ws/events` | `entity_types`, `project_id`, `layers`, `sessions` | Every write, what moves in the graph, and the conversations named |
| `/ws/activity` | `project_id` or `workspace_slug`, `entity_types`, `statuses`, `last_seq` | The same as a journal, taken up again where one left it |
| `/ws/chat/{session_id}` | `last_event` | A conversation, in both directions |
| `/ws/run/{run_id}` | | The execution of a plan, and what its agents say |

---

## Cockpit -- Protected

What asks for somebody, who works, and what runs. `?workspace_slug=` narrows to a workspace; empty, it says nothing.

### GET /api/attention -- Protected

Everything that waits for somebody, in one answer: `threads` (a plan that is under way or stuck), `waiting` (a live agent asks
a question or a permission), `orphans` (the same, whose agent is gone), `runner`, `thinking` (RFCs, decisions, notes to review,
alerts that nobody has seen), `unattached` (conversations of no plan). A source that fails is named in `source_errors` with what
it leaves incomplete; the rest is answered. An unknown workspace has nothing to show.

### GET /api/agents/live -- Protected

Every agent whose process is running, whatever started it: `agents` (those that wait for somebody first), `total`,
`waiting_input`, `streaming`, `idle`.

### GET /api/activity/snapshot -- Protected

The plan runs, the protocol runs and the conversations that are under way, for a first screen.

**Query:** `project_id` (wins) or `workspace_slug`; `limit`, of each family (50, at most 200), within what was asked. An unknown
project or workspace is a `404`.

`last_event_seq` is where the feed was before anything was read: connect to `/ws/activity?last_seq=…` with it, and nothing that
happened meanwhile is missed.

### GET /api/alerts -- Protected

What the server asks somebody to look at, the most pressing first; those that somebody has seen come last.

**Query:** `project_id` (wins) or `workspace_slug`, `limit` (50, at most 200), `offset`. The same condition met again is one alert,
whose `occurrence_count` grows. Raising one, meeting it again and seeing it are told on `/ws/events` (`alert`, `created` then
`updated`), under the id of the one that is kept.

### POST /api/alerts/{alert_id}/acknowledge -- Protected

Somebody has seen it: it presses no more. The first one who says so stays the one who did.

```json
{"acknowledged_by": "ada"}
```

It is optional (`api`); an agent signs by itself. The answer says who: `{"id": "uuid", "acknowledged": true, "acknowledged_by": "ada"}`.

---

## Chat Sessions -- Protected

REST endpoints for managing chat sessions. Streaming chat is handled via the WebSocket route above.

A server that runs no chat answers `501` (`the chat is not enabled on this server`) to what needs one (opening a session,
talking in it, reading its messages, setting the chat, running a plan or delegating a task). What it keeps of the sessions
is still read, renamed and deleted.

An agent session's token writes to the sessions that it opened (and annotates its own); a person's to all of them. What
only a person chooses (the routing and the effort of a session, its move to another provider, the settings of the chat,
the lasting permission rules) is a `403` for an agent.

### GET /api/chat/sessions -- Protected

List chat sessions, the last updated first, each with the plans, the tasks and the RFCs it is linked to.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `project_slug` | string | Filter by project |
| `workspace_slug` | string | Filter by workspace (its sessions, and those of its projects) |
| `plan_id` / `task_id` | uuid | Those linked to this plan (or to one of its tasks), or to this task |
| `include_detached` | boolean | With the sessions that a run or another session opened (default `false`) |
| `limit` | integer | Max items |
| `offset` | integer | Items to skip |

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/chat/sessions?project_slug=my-project"
```

A live session carries `activity` (also served for every live session by
`GET /api/chat/live-activity`): `live`, `streaming`, `pending_permissions`, `monitors`,
`bash_tasks`, and — additive, absent when not known — `state` and `state_reason`.
`state` is what the session does in its current segment, deduced without any model
from the tail of its events, those counts and the clock (`chat::segment_state`):

| `state` | Meaning |
|---|---|
| `working` | a turn runs: a tool is in flight, the model thinks, or a turn is planned |
| `writing` | text is being written now |
| `reporting` | the turn ended on something addressed to a person (or its end is not proven) |
| `watching` | a monitor or a background command runs between turns |
| `waiting_on_person` | a permission, a question, a secret or a queued message |
| `done` | the turn ended, its answer went to its spawner (or there was none), no watch, no queue, nothing planned |
| `stalled` | streaming, but no event for 30 minutes |

`state_reason` is `{ rule, event?, age_ms }`: the rule that decided, the event it read and
that event's age. A `done` session (either engine) is released (closed the way the idle
cleanup closes it: the thread stays, the next message resumes it).

### POST /api/chat/sessions -- Protected

Create a new chat session, with its first message.

```bash
curl -X POST http://localhost:8080/api/chat/sessions \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"message": "Where is the authentication?", "project_slug": "my-project"}'
```

### GET /api/chat/sessions/{id} -- Protected

Get session details. Besides the listing's fields, the single-session read carries
`capabilities`, `effective_capabilities`, and the spend of the session with its sub-agents
(`Agent` tool): `total_cost_usd` is the session's OWN spend, `children_cost_usd` what its
sub-agents spent (kept apart so its routing decision is not charged twice), and
`aggregated_cost_usd` = `total_cost_usd` + `children_cost_usd`. The listings do not carry the
last two.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/chat/sessions/{id}
```

### PUT /api/chat/sessions/{id}/routing -- Protected (human only)

Change how THIS conversation is routed, from its next turn on (the chat menu). Stored on
the session only, never in the global or project routing settings.

- `{"auto": true}`: hand it back to PO (`routing_mode: full`, `routed_by: auto`, an imposed model is released).
- `{"auto": false, "routing_pool": [{"provider": "claude-code", "model": "claude-opus-5"}]}`: one model = strict
  (`primary`, that model set now and never substituted); two or more = `mixed` (PO routes among them).

One conversation = one provider: per turn, only the ticked models of the session's provider are candidates;
moving to another provider is `POST /api/chat/sessions/{id}/switch-provider`. Answers the `ChatSession`.
400 `invalid_routing_pool` | `routing_pool_other_provider`, 404 unknown session, 403 agent token.
In `auto` (mode `full`) with the learning stage `auto`, PO itself may move the conversation to another
consented provider before a turn (never a provider or model the user imposed, never two moves in a row):
the same relay as the switch route, stated by `conversation_relayed` with `moved_by: "auto"`.

The switch route refuses with 400 `{error, code, retryable: false}`: `empty_message` (no message) and `same_provider` (already on that provider, `provider_id` set); 400 without code for an invalid session id, 404 unknown session; any other refusal is the one of opening the new session (e.g. 403 `endpoint_not_allowed` without the project's consent).

```bash
curl -X PUT -H "Authorization: Bearer <JWT>" -H "Content-Type: application/json" \
  -d '{"auto": true}' http://localhost:8080/api/chat/sessions/{id}/routing
```

### GET /api/chat/auto-models -- Protected (the person only)
### PUT /api/chat/auto-models -- Protected (the person only)

The models the signed-in person's Auto may choose among (AUTO-L). Stored per person (`LlmSetting` scope
`person:<sub>`), never globally: one person's list never steers anybody else's Auto. Read and written by that
person's own session only (403 for an agent session, MCP, vault, service or anonymous token).

- `GET` answers `{"models": [{"provider", "model"}], "all_available": bool}`; `all_available: true` (and
  `models: []`) when no list is set: Auto chooses among every available model, as before.
- `PUT {"models": [...]}` replaces the list (blanks trimmed, duplicates dropped, 500 at most); `[]` removes it.
  400 `invalid_auto_models`, 422 unknown field.

The list bounds an Auto conversation (`routing_mode: full`) with no models ticked: the opening decision, every
per-turn decision and a provider move through the relay. A conversation's own ticked models always win. A listed
model no longer available (instance deleted, consent withdrawn, unhealthy) silently leaves the pool; when nothing
listed can serve, Auto uses every available model and the decision's reason says so
(`narrowed: auto_models_unavailable`), never a blocked chat. A change applies from the next opening or resume.

```bash
curl -X PUT -H "Authorization: Bearer <JWT>" -H "Content-Type: application/json" 
  -d '{"models": [{"provider": "claude-code", "model": "claude-opus-5"}, {"provider": "deepseek", "model": "deepseek-chat"}]}' 
  http://localhost:8080/api/chat/auto-models
```

### DELETE /api/chat/sessions/{id} -- Protected

Delete a session.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/chat/sessions/{id}
```

### Context anchors -- Protected

The typed context of a conversation (`target_type` + `target_id`, roles `focus` /
`mention` / `origin`). Every answer carries the version of the session's anchor set
in `ETag: "<n>"` (and `version` in the body).

| Route | Effect |
|---|---|
| `GET /api/chat/sessions/{id}/anchors` | `{session_id, version, anchors}` |
| `POST /api/chat/sessions/{id}/anchors` | body `{target_type, target_id, roles?, snapshot_name?, snapshot_path?, snapshot_type?, rev?}`; `201` created, `200` already there with those roles (nothing written) |
| `PATCH /api/chat/sessions/{id}/anchors/{anchor_id}` | body `{action: "promote"\|"demote", role, version?}` |
| `DELETE /api/chat/sessions/{id}/anchors/{anchor_id}?version=` | removes it (never the origin) |
| `GET /api/chat/anchored-sessions?target_type=&target_id=&state=&limit=&cursor=` | reverse read: `{items: [{session, anchor}], next_cursor?}`, `limit` 1..=100 (default 20) |

- **Who placed the anchor is taken from the token, never from the body** (a `by`
  or `placed_by` key is ignored): a person's own session token places as `user`;
  an agent session's token, an MCP token, a vault token and the anonymous user
  place as `agent`. An agent may only add a `mention`. Only a `user` anchor on a
  project or a workspace opens that project's content to the conversation.
- An agent session's token writes only on its own session or a session it spawned.
- `If-Match: "<n>"` on a mutation: refused with `409`
  `{error, code: "anchor_set_version_conflict", current: {version, anchors}}` (and
  the current `ETag`) when the set changed since `<n>`. The other refusals:
  `400` (invalid target, role, last role), `403` (`origin_immutable`,
  `agent_cannot_focus`, `agent_role_forbidden`), `404` (session or anchor),
  `409` (`focus_cap_reached`, `session_cap_reached`, `already_anchored`,
  `anchor_version_conflict`, `origin_already_exists`), each with its `code`.
- Every committed change emits on `/ws/events` a `chat_session` / `updated` event
  whose payload is `{anchors: {change, anchor_id, target_type, target_id, roles,
  state, by, version}}`. A no-op emits nothing.

### POST /api/chat/sessions/{id}/cancel-tools and /cancel-task/{task_id} -- Protected

Stop the running tools of a session (the turn goes on), or one background task
(`task_id` = the `tool_use` that started it, as in `active_tasks_update`). Works on
both engines and across instances (NATS request/reply to the instance holding the
session). `200` with `{cli_pid?, killed_pids, capped}` / `{task_id, killed_pids,
capped}` when the cancel was done (`capped: true`: per-session cap hit). Otherwise a
typed error body `{error, code, retryable}`, never a `200`:

| Status | `code` | Meaning |
|---|---|---|
| 422 | `unsupported` | the provider cannot (`tool_cancel`: Claude Code over SSH or off Unix; `background_tasks`) |
| 409 | `owner_unreachable` | no instance holds the session live (same answer with or without NATS): nothing runs, nothing was cancelled — a client shows it as "already stopped"; not retryable |
| 504 | `owner_timeout` | no answer in time (8 s on the owner, 10 s for the asker); the cancel may still happen. `retryable: false` for cancel-tools (a retry would stop tools started since), `true` for cancel-task |
| 410 | `session_gone` | only the instance that just lost the session answered. cancel-task: after a 1.5 s grace for the real owner, `retryable: true` (asking again reaches the new owner). cancel-tools: only once the asker's 10 s are over (a real owner slower than 1.5 s still answers), `retryable: false` (the tools may or may not have been stopped; a retry would stop tools started since) |
| 502 | `owner_protocol` / `owner_failed` / `relay_failed` | unreadable answer / the owner failed / the request could not be sent |

Asking cancel-task again for a task already signalled (a retry after a
`410`/`504`, a second click, two concurrent stops, within the 5 s it stays listed as
stopping) is a no-op: `200` with empty `killed_pids`, the signal is not sent twice
and the cap counts it once. A task stopped in its first second, before its process
is known, answers `200` with empty `killed_pids` too; its process is signalled as
soon as it is found (about a second later), and until then asking again is not a
no-op. When several processes started in that same second (two tools at once), none
is signalled automatically, since the first one found may belong to the other tool:
asking again signals the one recorded. A task whose process was found dead is never
signalled (its pid may belong to another process by then): asking is the no-op.

A provider refusal is also announced on the session's stream as
`error { code: "cancel_refused", reason: <capability> }`. Over the WebSocket, a
`cancel_tools` frame is answered asynchronously; a failure the client was not
already told of comes back as `error { code: "cancel_failed", reason: <code above> }`.

Rolling upgrades: the request/reply payload is versioned (`"v": 2`); an older
instance asking gets the format it reads, and nothing it would take for a failure.
In a mixed cluster (instances on a release before P12 next to newer ones):

- cancel-tools on a session an older instance holds: the older one stops the tools
  but does not answer, so the newer asker reports `504 owner_timeout`
  (`retryable: false`), although the tools were stopped.
- cancel-task on a session an older instance holds: the older one has no
  cancel-task listener at all, so NATS reports no responders and the newer asker
  answers `409 owner_unreachable` ("already stopped") **while the task is still
  running** there. Nothing was cancelled; the task can only be stopped from the
  instance holding the session.

Deploy all instances together to avoid both.

### Talking in a session, over REST -- Protected

The same paths as the frames of the WebSocket: a dead socket never leaves a turn that cannot be stopped, nor a question
without an answer.

| Route | Effect |
|---|---|
| `POST /api/chat/sessions/{id}/messages` | body `{content, attachments?, refs?}`; `{routed: "local"\|"remote"\|"resumed"\|"resumed_after_send_failure", turn_id?}`. A session that stopped is started again; when it cannot be, the body is the typed refusal of an opening (`docs/api/provider-errors.md`) |
| `POST /api/chat/sessions/{id}/permissions/{request_id}` | body `{allow, scope?: "once"\|"session"\|"always"}`; `403` in the session of another person, `404` never asked, `409` already decided, `410` the program that asked is gone |
| `POST /api/chat/sessions/{id}/interrupt` | body `{scope?: "turn_and_tools"\|"turn", cascade?}`, or nothing; always `200`: `delivered` says whether a turn was stopped, `cascade: {stopped, total}` what became of the sessions it opened |
| `POST /api/chat/sessions/{id}/close` | ends the turn and the program, keeps the session: the next message starts it again. Closing twice is a `200`; `409` when another instance has it |
| `PUT /api/chat/sessions/{id}/effort` | body `{effort: "auto"\|"low"\|...\|"max"\|null}` (human only); `400` `invalid_effort` or `effort_not_supported` (with `supported`) |
| `POST /api/chat/sessions/{id}/switch-provider` | body `{provider, model?, message, attachments?, refs?}`, the last two as for a message (human only): a new session there, told what was said, and this one closed. `400` `same_provider` / `empty_message` |
| `POST /api/chat/subagents` | body `{prompt, description?, subagent_type?, session_id?}`, by the token of an agent session: a sub-agent of that session, whose report comes later as a message |
| `GET /api/chat/sessions/{id}/background-tasks` | `{tasks}`: the monitors and the background commands that run |

### What a session opened, cost and is about -- Protected

| Route | Answer |
|---|---|
| `GET /api/chat/sessions/{id}/children` | the sessions that it opened |
| `GET /api/chat/sessions/{id}/tree` | all of them, and those that they opened: `title`, `message_count`, `updated_at`, `activity` (what it does now, absent when it does nothing), `depth`, `provider_id`, `model`, `cost_usd`, `subtree_cost_usd`, `status` (`active` / `closed`) |
| `GET /api/chat/sessions/{id}/usage` | its tokens, in all and by turn, with the share read from the cache |
| `GET /api/chat/runs/{run_id}/sessions`, `/costs` | the sessions of a run, and what it cost by model, provider and task class |
| `GET /api/plans/{id}/sessions`, `GET /api/tasks/{id}/sessions` | `[{session, links, source}]`: linked by the runner, by an agent or by hand |
| `POST /api/chat/sessions/{id}/associate` | body `{entity_type: "Plan"\|"Task", entity_id, source?}`; `404` when the session, the plan or the task does not exist |
| `DELETE /api/chat/sessions/{id}/associate/{entity_type}/{entity_id}` | `204`, or `404` when it was not linked to it |
| `POST /api/chat/sessions/{id}/discussed` | body `{entities: [{entity_type, entity_id}]}`: `{created}`; `GET` reads them (`?project_id=`) |

### Settings of the chat -- Protected (human only to change)

| Route | Effect |
|---|---|
| `GET` / `PATCH /api/chat/config` | `mode`, `allowed_tools`, `disallowed_tools`, `default_model`, `process_path`, `claude_cli_path`, `auto_update_cli`, `auto_update_app`. What is not said does not change, an empty path is none. Kept in `config.yaml` when the server has one |
| `GET` / `PUT /api/chat/config/permissions` | its permission part alone |
| `GET /api/chat/models` | the Claude models that a selector shows (public: the first steps of the interface come before one signs in) |
| `GET /api/chat/permission-rules[?project=]`, `DELETE .../{id}` | what the caller allowed for good (`always`), and taking it back; `enabled: false` on a server that keeps none |
| `GET /api/chat/effort/stalls` | the turns that called no tool or stopped short, by the effort they ran at |
| `GET /api/chat/cli/status`, `/cli/auth-status`, `POST /api/chat/cli/install`, `GET /api/chat/detect-path` | the Claude Code CLI of this server: its version, its account, installing it, and the `PATH` of a login shell |

### GET /api/chat/sessions/{id}/messages -- Protected

List what was said and done in a session: each event as the stream gave it, with its rank (`seq`) and its time.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `limit` | integer | Max items (default 50, at most 1000) |
| `offset` | integer | Items to skip |
| `around` | number | A time, in seconds since the epoch: the page that has it in its middle. `offset` is then in the answer |

A tool result that was too long for a model is kept apart: the `tool_result` has its start and its end, around
`...(result spilled: <key>, <N> bytes)...`, and a `tool_result_spill` event says `{key, tool_result_id, bytes}`.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/chat/sessions/{id}/messages?limit=50&offset=0"
```

### GET /api/chat/sessions/{id}/work -- Protected

What the conversation works on: `{plans: [{id, title, status}], tasks: [{id, title, status, plan_id, done, steps, step}]}`.
The tasks that it is linked to and that are `in_progress` or `blocked`, with how many of their steps are over and the one
that is under way; the plans that are `in_progress`, and those of these tasks. The 50 last links of each kind are looked at.

### GET /api/chat/sessions/{id}/spilled/{key} -- Protected

All of such a result: `{text, bytes, next}`, 256 KiB at most at once. `next` is the `from` of the rest, and is not there at
the end. `seq`: the rank of the `tool_result`, when it is known; without it, the text is looked for among the last 2 000
events. 404 when there is none, 400 when `from` is in the middle of a character.

### GET /api/chat/search -- Protected

Search across chat messages.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/chat/search?q=authentication"
```

### POST /api/chat/sessions/backfill-previews -- Protected

Backfill preview data for existing sessions: the title and preview of a session that has none
(from its first `user_message`, then from Meilisearch), and the record of the sessions the agent
engine served before it kept one (`message_count` from their `user_message` events, raised never
lowered; `total_cost_usd` from their `result` events when it has none). Idempotent. The response
counts each phase: `from_neo4j`, `from_meilisearch`, `agent_records`.

```bash
curl -X POST -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/chat/sessions/backfill-previews
```

---

### GET /api/chat/providers/{id}/consents -- Protected
### PUT /api/chat/providers/{id}/consents -- Protected (human only)

Who lets their content go to one instance: `{provider_id, origin, asks_nobody, outside, projects: [{slug, name,
consent}]}`. Every project is there, `consent: null` for one that gave none and `name: null` for one that is gone;
`consent.valid` is false once the instance went elsewhere or changed its key.

`PUT {"origin": "https://api.example.com", "allow": ["my-project"], "withdraw": ["other"], "outside": true}` changes
several at once and answers the same. What it does not name stays as it is. Nothing is written when one is refused: 404
unknown project or instance, 409 `origin_mismatch`, 400 a project on both sides, 403 `root_required` for `outside`. The
[guide](../guides/providers.md) has the route of each project.

## Network Tools of Native Sessions -- Protected

What a project consents to for the network tools of `nexus-tools` (`WebFetch`, `WebSearch`, the
browser), and the search engines. Mutations are human only (403 for an agent token). A refused body is
400 `{error, code, retryable: false}` and never echoes the value sent. Shipping and the default path of
`nexus-tools`: [Providers guide](../guides/providers.md#files-shell-and-web-of-a-native-session-nexus-tools).

### GET /api/projects/{slug}/network-tools -- Protected

```json
{
  "project": "my-project",
  "origins": [{"origin": "https://docs.rs", "consented_by": "me@example.com", "consented_at": "2026-10-10T09:00:00Z"}],
  "browser": {"allowed": true, "available": true,
              "authorized_by": "me@example.com", "authorized_at": "2026-10-10T09:00:00Z"},
  "search_engines": [{"id": "brave", "engine": "brave", "base_url": null, "credential_ref": "vault:brave",
                      "origin": "https://api.search.brave.com", "grant_id": "tool:brave",
                      "key_granted": true, "origin_consented": false}]
}
```

404 `project_not_found`.

### PUT /api/projects/{slug}/network-tools/origins -- Protected (human only)

`{"origin": "https://docs.rs"}`. A URL is reduced to its origin (`https://Docs.rs:443/x` → `https://docs.rs`).
Only `http`/`https`, no credentials: else 400 `invalid_tool_origin`. Answers the stored consent. A native
session of the project is offered `WebFetch` once any origin is consented; each call is judged on its own origin.

### DELETE /api/projects/{slug}/network-tools/origins?origin={origin} -- Protected (human only)

204; 404 `tool_origin_not_found`. Running sessions read the consent at each call.

### PUT /api/projects/{slug}/network-tools/browser -- Protected (human only)

`{"allowed": true|false}` → `{allowed, available, authorized_by?, authorized_at?}`. 400 `invalid_browser_setting`.

`allowed` and `available` are two different floors, and the Network tools panel says which is which:

* `allowed` is THIS PROJECT's consent, written by this route.
* `available` is what THIS INSTALLATION provides, which no request changes: `true` when a native
  session opened here would get a browser -- the Obscura executable configured by the operator
  (`chat.obscura_browser` / `OBSCURA_BROWSER`), or else the one embedded in `nexus-tools`
  (release builds, `nexus-tools obscura mcp`). It is `false` for a build without the `obscura`
  feature (the macOS Intel legacy archive, 10.15-13.3) and for a server with no `nexus-tools`.
  It is resolved by the attachment's own code, so the answer cannot drift from what opening a
  session does.

A project may consent either way: with `available: false` the consent is recorded and takes effect
the day the installation provides a browser.

### GET /api/chat/search-engines[?project={slug}] -- Protected

The search engines (tool providers), each with `origin`, `grant_id` (`tool:<id>`), `key_granted`, and with
`?project=` `origin_consented`. When the server's nexus-tools embeds Obscura and no `obscura` engine is
declared, the list also holds the built-in `{"id": "obscura-builtin", "engine": "obscura", "builtin": true}`
(not stored, not deletable): a project that consents to `https://html.duckduckgo.com` gets a keyless
`WebSearch` from it when no other engine is attached.

The list is in the order the engines are queried in: the order chosen with `PUT` below, the engines it
does not name after, by id (without a chosen order, by id, the built-in engine last).

### PUT /api/chat/search-engines -- Protected (human only)

`{"order": ["home", "brave"]}`: the order a native session's `WebSearch` tries the engines in (stored as
`search_engine_order`, scope `global`; `nexus-tools` gets its `--search-engine` flags in this order and
falls back down the list). Each id names an engine listed now, at most once; an engine left out, or declared
later, comes after the named ones. 200 with the engines in their new order. Codes:
`invalid_search_engine_order` (another shape, a duplicate), `search_engine_not_found` (an id no engine has).

### POST /api/chat/search-engines -- Protected (human only)

`{"id": "brave", "engine": "brave", "credential_ref": "vault:brave"}` or
`{"id": "home", "engine": "searxng", "base_url": "http://localhost:8888"}` or
`{"id": "obscura", "engine": "obscura", "credential_ref": "none"}` (keyless, no `base_url`: the executable is
the server's `chat.obscura_path` / `OBSCURA_BIN` (absolute), else the engine embedded in nexus-tools, else
`dsh-obscura-nav` on the `PATH`; origin `https://html.duckduckgo.com`). 201 with the engine.
Codes: `secret_value_refused` (a `key`, `api_key`, `token`... field), `invalid_search_engine`,
`invalid_search_engine_id`, `unknown_search_engine`, `invalid_search_engine_url`, `invalid_credential_ref`,
`credential_ref_required`; 409 `search_engine_exists`. The key is then granted with `POST /api/vault/grants`,
scope `{"kind":"provider","value":"tool:<id>"}`, naming exactly the secret of `credential_ref`.

### DELETE /api/chat/search-engines/{id} -- Protected (human only)

204 (its `tool:<id>` grants are revoked too); 404 `search_engine_not_found`.

---

## Tool Servers of Others -- Protected

The MCP servers that this one is plugged into: their tools are given to the agents with its own, as
`<server_id>::<tool>`. The base remembers them, and they are plugged in again when the server starts.

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /api/mcp-federation/servers | Those that are plugged in, and those that are known and did not answer (`status: "disconnected"`) |
| GET | /api/mcp-federation/servers/{id} | One of them. `stats` says how many calls and errors, `error_rate` (0 to 1), and `latency_p50`, `latency_p95` in milliseconds, null while nobody called it |
| POST | /api/mcp-federation/servers | Plugs one in: `{server_id, display_name?, transport}`, with `command`, `args`, `env` (`stdio`) or `url`, `headers` (`sse`, `streamable_http`). 201; 409 if this name is taken; **502 with the reason** if it does not answer as it should: for a program, what it said on its error output. A program gets the variables of `env`, and of those of PO the ones that an agent gets (`CHAT_CHILD_ENV_INHERIT` adds to them) |
| DELETE | /api/mcp-federation/servers/{id} | Takes it out, and forgets it |
| GET | /api/mcp-federation/servers/{id}/tools | Its tools: what each takes, whether it only reads, those of PO that look like it, and the rule by which an assistant that calls it is refused (`refused_by`: `allow_mutations`, `allowed_servers`, or null). None while it is disconnected |
| POST | /api/mcp-federation/servers/{id}/probe | Tries again those of its tools that only read: `{server_id, probed, total}` |
| POST | /api/mcp-federation/servers/{id}/reconnect | Plugs it in again, the way it was. While the new one has not answered, the one that is there stays |

A server that is slow to answer keeps nobody else waiting: neither these routes nor the conversations.

---

## Vault -- Protected

The secrets of a person, and what the agents may read of them. No answer says a value but `agent/read`.
Every route but the last three asks for a person (403 for an agent); what widens what can be read also
asks for the `x-vault-proof` header, which `init` and `unlock` give to who typed the passphrase.

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /api/vault | Whether it is open and until when, the names of the secrets, the grants, what agents ask for |
| POST | /api/vault/init | `{passphrase, minutes?}` → 201 `{unlocked_until, unlock_proof}`; 409 if there is one |
| POST | /api/vault/unlock | The same; 403 for a wrong passphrase, longer and longer after a few; 12 hours at most |
| POST | /api/vault/lock | 204 |
| PUT | /api/vault/secrets/{name} | `{value, description?}` → 204 (proof) |
| DELETE | /api/vault/secrets/{name} | 204 (proof) |
| POST | /api/vault/grants | `{secrets, scope, minutes?, note?}` → 201 (proof); 30 days at most. One to a project goes with the project |
| DELETE | /api/vault/grants/{id} | 204 |
| POST | /api/vault/requests/{id}/answer | `{action: "provide" \| "grant" \| "decline", ...}` (proof or passphrase, but to decline) |
| POST | /api/vault/agent/read | `{name}` → the value, `text/plain` (token of an agent) |
| POST | /api/vault/agent/requests | `{name, reason}`: a card in the conversation asks the person (token of an agent) |
| GET | /api/vault/agent/available | What this conversation may read (token of an agent) |

---

## Health Check

### GET /health -- Public

Whether the server is of use: `200` while its base answers, `503` (`unhealthy`) when it does not. A
service that says nothing for 5 seconds is `disconnected`: a probe never waits for longer.

```bash
curl http://localhost:8080/health
```

**Response:**
```json
{
  "status": "ok",
  "version": "0.1.0",
  "storage_backend": "default",
  "services": { "neo4j": "connected", "meilisearch": "connected", "nats": "disabled" },
  "storage_capabilities": { "vector_search": true, "...": true },
  "storage_refuses_writes": null
}
```

`storage_refuses_writes` says why nothing can be written, when it is so: see
[When the disk is full](../guides/supervision.md#when-the-disk-is-full).

`degraded`: the base is only read, the search does not answer, or the files that the server holds open are close to the
limit, or cannot be counted (their number is in `GET /api/diagnostics/resources`). `services.neo4j`
is the base and `services.meilisearch` the search, whatever engine serves them.

### GET /api/diagnostics/resources -- Protected

The files and the connections that the server holds open, and how many it refused since it started:
`open_fds`, `fd_soft_limit`, `fd_percent`, `fd_alert`, `fd_measure_error`, `connections`,
`max_connections`, `connections_rejected`, `accept_errors`. What cannot be counted is `null`, with
its reason. See [File descriptors](../guides/file-descriptors.md).

### GET /api/server/addresses -- Protected

Where a phone, or another computer, finds this server.

```json
{ "public_url": "https://po.example", "is_open": true, "nearby": ["http://my-mac.local:8080", "http://192.168.1.20:8080"] }
```

`public_url` is `server.public_url`, and is absent without one. `is_open` says whether the server listens to its network;
when it only listens to its own computer (`server.bind_addr: 127.0.0.1`), `nearby` is empty. The name of a Mac comes
before its address, which its network can change.

### GET /api/setup-status -- Public

`{ "configured": true }` once somebody went through the setup wizard.

---

## Version Info

### GET /api/version -- Public

Get server version, build information, and enabled features.

```bash
curl http://localhost:8080/api/version
```

**Response:**
```json
{
  "version": "0.1.0",
  "features": {
    "embedded_frontend": true,
    "serve_frontend": true,
    "refs_v1": true
  },
  "build": {
    "target": "aarch64-macos",
    "profile": "release",
    "git_sha": "0ab7a21f5c0e4c4a9b2d3e6f7a8b9c0d1e2f3a4b"
  },
  "update": { "current": "0.0.17", "current_build": "0.0.17+359 (0ab7a21f)", "...": "..." }
}
```

`build.git_sha` is the full sha of the commit the binary was built from (`git rev-parse HEAD` at build time); `null` when the build had no git (Docker image without `.git`). It is what `cargo xtask in-service` compares with `origin/main` to say whether what runs is main — see [Operations: after-merge checks](../guides/operations.md). `update` is present only while the update service runs.

### POST /api/update/check, /install, /restart -- Protected (a person only)

Look for the next release now, put it on the disk, start again with it. An agent's token is refused
(`403`): the program is replaced, and every conversation ends.

`check` and `install` answer the `update` object of `GET /api/version`; `install` answers `202` and
goes on behind the answer (`installing`, then `staged_version` or `install_error`). `restart` answers
`202` with `{ "restarting": true, "in_ms": 750 }`. `409` says why there is nothing to do: checks are
disabled, no newer release is known, one is already being installed, this deployment cannot replace
itself, nothing is staged, or nobody would start the server again. `501`: the update service does not run.

---

## Pagination

List endpoints support pagination with these query parameters:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | integer | 50 | Max items per page (max: 100) |
| `offset` | integer | 0 | Items to skip |
| `sort_by` | string | varies | Field to sort by |
| `sort_order` | string | desc | Sort direction: `asc` or `desc` |

### Response Format

```json
{
  "items": [...],
  "total": 42,
  "limit": 50,
  "offset": 0,
  "has_more": false
}
```

---

## Projects

### GET /api/projects -- Protected

List all projects.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `search` | string | Search in name, slug and description |
| `limit` | integer | Max items |
| `offset` | integer | Items to skip |
| `sort_by` | string | `name`, `created_at` or `last_synced` |
| `sort_order` | string | `asc` or `desc` |

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/projects?limit=10"
```

**Response:**
```json
{
  "items": [
    {
      "id": "uuid",
      "name": "My Project",
      "slug": "my-project",
      "root_path": "/path/to/project",
      "profile": "software",
      "description": "Project description",
      "created_at": "2024-01-15T10:00:00Z",
      "last_synced": "2024-01-15T10:30:00Z",
      "file_count": 127,
      "plan_count": 3
    }
  ],
  "total": 1,
  "limit": 10,
  "offset": 0,
  "has_more": false
}
```

### POST /api/projects -- Protected

Create a new project.

```bash
curl -X POST http://localhost:8080/api/projects \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "My Project",
    "root_path": "/path/to/project",
    "description": "Optional description",
    "slug": "my-project"
  }'
```

**Request Body:**
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | Yes | Project name |
| `root_path` | string | No | Absolute path to codebase (`~` is expanded): its code is read, then watched. Omit (or `null`) for a `work` project; it is then returned as `null` and sync is a no-op |
| `profile` | string | No | `software` (default) or `work`. Projects created before profiles existed are `software` |
| `description` | string | No | Project description |
| `slug` | string | No | What names the project in a path: no spaces, `/`, `\`, `?`, `#` or `%`. That of the name when it is not said |

**Response:** Created project object.

### GET /api/projects/{slug} -- Protected

Get project details.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/projects/my-project
```

### PATCH /api/projects/{slug} -- Protected

Update a project's name, description, root_path, or profile.

```bash
curl -X PATCH http://localhost:8080/api/projects/my-project \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"description": "Updated description", "name": "New Name"}'
```

**Updatable Fields:** `name`, `description` (`null` clears it), `root_path` (an empty string clears it; the code of a new directory is read, then watched), `profile`

### DELETE /api/projects/{slug} -- Protected

Delete a project with its plans, their tasks, its milestones, its releases and
what was read of its code. Its notes and decisions are archived. Its folder is
not touched.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/projects/my-project
```

### POST /api/projects/{slug}/sync -- Protected

Sync project files to the knowledge graph. What did not change is skipped, unless `?force=true`.

```bash
curl -X POST -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/projects/my-project/sync
```

**Response:**
```json
{
  "files_synced": 127,
  "files_skipped": 12,
  "files_deleted": 1,
  "symbols_deleted": 4,
  "errors": 0
}
```

`skipped_reason` says why when there was nothing to read: the project has no directory, or it is not there.

A sync goes on to its end when nobody waits for it any more. One that lasts for more than 45 seconds answers
`202 {"status": "running", "reason": "…"}`: `last_synced` changes when it is done, and a `project` `synced` event is sent.

### GET /api/projects/{slug}/plans -- Protected

List plans associated with a project.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/projects/my-project/plans
```

### GET /api/projects/{slug}/code/search -- Protected

The files of a project that answer the best, without their score: an array of the `document` of `GET /api/code/search`,
which takes the same words.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/projects/my-project/code/search?q=authentication&limit=10"
```

### GET /api/projects/{slug}/code/map -- Protected

The code of a project seen from above: its folders and its files, as deep as there is room for (at most 260 parts), the
biggest first. `folder` is a path from the root of the project; without it, all of it. An unknown folder is a 404.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/projects/my-project/code/map?folder=src/chat"
```

```json
{
  "folder": "src/chat", "files": 214, "is_counted": true,
  "parts": [
    {"path": "src/chat/provider", "kind": "folder", "files": 41, "symbols": 1630, "commits": 5.2},
    {"path": "src/chat/provider/mod.rs", "inside": 0, "kind": "file", "files": 1, "symbols": 88, "commits": 31.0},
    {"path": "src/chat/provider", "inside": 0, "kind": "rest", "files": 17, "symbols": 210, "commits": 2.1}
  ],
  "links": [[1, 2, 6]]
}
```

- `inside`: the place, in `parts`, of the folder that holds a part. A folder that holds none here is too small for what it
  holds to be seen: one asks for it alone. `rest`: the small ones of a folder, together, under the path of the folder.
- `symbols`: the functions and the types. `commits`: how many changed each file, on average; absent as long as the changes of
  the project were not counted (`is_counted`).
- `links`: `[from, to, imports]`, between parts that hold no other one here; the 5 000 strongest. `outside`: how many imports
  of a part go out of the folder that was asked, and how many come from there; absent when there is none.

### GET /api/projects/{project}/roadmap -- Protected

Get aggregated roadmap view. `{project}` is the project's id or its slug.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/projects/my-project/roadmap
```

**Response:**
```json
{
  "milestones": [...],
  "releases": [...],
  "progress": {
    "total_tasks": 45,
    "completed_tasks": 12,
    "percentage": 26.7
  },
  "dependency_graph": { "nodes": [...], "edges": [{ "from": "...", "to": "..." }] }
}
```

`dependency_graph` holds every task of the project, and the dependencies with both ends in it.

### GET /api/projects/{slug}/graph -- Protected

The graph of a project, layer by layer. `GET /api/workspaces/{slug}/graph` answers the same for all the projects of a workspace: each id is prefixed with `{project slug}::`, and `projects` says what each holds.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/projects/my-project/graph?layers=code,knowledge&limit=2000"
```

**Query Parameters:**

| Param | Description |
|-------|-------------|
| `layers` | Comma-separated: `code` (default), `fabric`, `knowledge`, `neural`, `skills`, `behavioral`, `pm`, `chat` |
| `limit` | Nodes of a layer (default 5000, at most 20000; 5000 for a workspace). Every kind of a layer has its share of it |
| `community` | Only the files of this community, with their symbols |
| `since`, `updated_after` | The `synced_at` of an earlier answer: only what changed since |
| `include_deleted` | Also what is gone since: `deleted_nodes`, `deleted_edges` |

An edge is sent when both its ends are there. An end that is in a layer which was not asked for counts as there: the layers can be asked for one after the other.

An answer to `since` or `include_deleted` carries `synced_at`, to send back as `since` (the header `X-Graph-Synced-At` always has it). It is known for fifteen minutes, by the process that gave it. When `deletions_tracked` is `false`, load the graph again.

### GET /api/projects/{slug}/intelligence/summary -- Protected

What is known of a project, in numbers: `code`, `knowledge`, `fabric`, `neural`, `skills`, `behavioral`, `pm`, `chat`. Each number is exact, however much there is. `GET /api/workspaces/{slug}/intelligence/summary` answers `per_project`, and `aggregated` for all of them: an average weighs each project by what it holds, and a skill or a protocol that is for all the projects is counted once. That answer is kept for 20 seconds (`WORKSPACE_INTELLIGENCE_TTL_SECS`).

### GET /api/projects/{slug}/embeddings/projection -- Protected

The notes of a project as points, near one another when their embeddings are alike, with the synapses between them and the skills in the middle of their notes. `dimensions` is 2 (default) or 3. The points stay where they are until a note comes, goes or is embedded again. `method` is `umap`, `circular_fallback` when it could not be used (fewer than four notes), `none` without a note.

### GET /api/projects/{slug}/health-dashboard -- Protected

How a project is: its balance, what nothing is linked to in it, its ten riskiest files, its last health report, and the last run of the protocol that keeps it up (`auto-maintenance`; `null` when it has none). A part that cannot be read is `null` and is named in `unread`.

### GET /api/projects/{slug}/auto-roadmap -- Protected

What to do about it: `issues`, the most serious first; the plans that are approved or under way, with their progress; what the last five health reports said; when the upkeep is due. `unread` names the parts that could not be read.

---

## Environments & Deployments

Describe where a project runs and what was deployed where. All routes are Protected.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/projects/{project_id}/environments` | List environments |
| POST | `/api/projects/{project_id}/environments` | Create (`name` unique per project -> 409 on duplicate) |
| GET / PATCH / DELETE | `/api/environments/{id}` | Read, update, delete (delete also removes its deployments) |
| GET | `/api/environments/{id}/deployments` | Paginated, newest first (`limit`, `offset`) |
| POST | `/api/environments/{id}/deployments` | Record a deployment |
| PATCH | `/api/deployments/{id}` | Update `status`, `notes`, `finished_at` |
| GET | `/api/projects/{project_id}/deployment-matrix` | Environments x latest deployment |

Environment: `{id, project_id, name, kind, url?, description?, config?, created_at}` where `kind` is `dev | staging | production | other` and `config` is a free JSON string.

Deployment: `{id, environment_id, version?, commit_sha?, status, notes?, created_by, started_at, finished_at?}` where `status` is `pending | running | succeeded | failed | rolled_back`. Moving to `succeeded`, `failed` or `rolled_back` stamps `finished_at` unless one is given. When a Commit with `commit_sha` exists, a `(Deployment)-[:DEPLOYS]->(Commit)` relation is created; otherwise the deployment is still recorded.

Invalid `kind` / `status` return 400. Matrix rows: `{environment, latest_deployment, recent_statuses}` with the last 5 statuses, newest first.

---

## Workspaces

Workspaces group related projects together for cross-project coordination.

### GET /api/workspaces -- Protected

List all workspaces.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `search` | string | Search in name/description |
| `limit` | integer | Max items |
| `offset` | integer | Items to skip |
| `sort_by` | string | `name` or `created_at` |
| `sort_order` | string | `asc` or `desc` |

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/workspaces?limit=10"
```

### POST /api/workspaces -- Protected

Create a new workspace.

```bash
curl -X POST http://localhost:8080/api/workspaces \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "E-Commerce Platform",
    "description": "Microservices for our e-commerce system",
    "slug": "e-commerce-platform"
  }'
```

**Request Body:**
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `name` | string | Yes | Workspace name |
| `description` | string | No | Workspace description |
| `slug` | string | No | URL-safe identifier (auto-generated) |

### GET /api/workspaces/{slug} -- Protected

Get workspace details.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/workspaces/e-commerce-platform
```

### PATCH /api/workspaces/{slug} -- Protected

Update a workspace.

```bash
curl -X PATCH http://localhost:8080/api/workspaces/e-commerce-platform \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"description": "Updated description"}'
```

### DELETE /api/workspaces/{slug} -- Protected

Delete a workspace.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/workspaces/e-commerce-platform
```

### GET /api/workspaces/{slug}/overview -- Protected

Get workspace overview with projects, milestones, resources, and components.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/workspaces/e-commerce-platform/overview
```

**Response:**
```json
{
  "workspace": {...},
  "projects": [...],
  "milestones": [...],
  "resources": [...],
  "components": [...]
}
```

### GET /api/workspaces/{slug}/projects -- Protected

List projects in a workspace.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/workspaces/e-commerce-platform/projects
```

### POST /api/workspaces/{slug}/projects -- Protected

Add a project to a workspace.

```bash
curl -X POST http://localhost:8080/api/workspaces/e-commerce-platform/projects \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"project_id": "uuid"}'
```

### DELETE /api/workspaces/{slug}/projects/{project_id} -- Protected

Remove a project from a workspace.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/workspaces/e-commerce-platform/projects/{project_id}
```

---

## Workspace Milestones

Cross-project milestones for coordinating tasks across multiple projects.

### GET /api/workspace-milestones -- Protected

List ALL workspace milestones across all workspaces.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `workspace_id` | uuid | Filter by workspace |
| `status` | string | `planned`, `open`, `in_progress`, `completed`, `closed` |
| `limit` | integer | Max items |
| `offset` | integer | Items to skip |

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/workspace-milestones?status=open"
```

### GET /api/workspaces/{slug}/objectives -- Protected

What a workspace goes toward: its own milestones and those of its projects, in
one list. What goes on comes first, by its date, then what has none, then what is
over, the last first.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/workspaces/e-commerce-platform/objectives?status=open,in_progress"
```

**Query Parameters:** `limit`, `offset`, `status` (several, separated by commas),
`search` (in the title, the description and the tags), `of` (`workspace`: its own;
`projects`: those of its projects), `project_id` (those of one project).

`project_id` is `null` for a milestone of the workspace, which is read and
changed at `/api/workspace-milestones/{id}`; one of a project is at
`/api/milestones/{id}`.

### GET /api/plans/{plan_id}/objectives -- Protected

The milestones that a plan is linked to, of its project or of a workspace, in
the same shape and the same order.

### GET /api/tasks/{task_id}/objectives -- Protected

The milestones where a task was put by itself, in the same shape and the same
order. Those of its plan are not told here, though it counts in them.

### GET /api/workspaces/{slug}/milestones -- Protected

List workspace milestones for a specific workspace.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/workspaces/e-commerce-platform/milestones?status=open"
```

### POST /api/workspaces/{slug}/milestones -- Protected

Create a workspace milestone.

```bash
curl -X POST http://localhost:8080/api/workspaces/e-commerce-platform/milestones \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Q1 Launch",
    "description": "Cross-project launch milestone",
    "target_date": "2024-03-31",
    "tags": ["launch", "q1"]
  }'
```

A date is a day (`2024-03-31`: when it begins, in UTC) or a moment
(`2024-03-31T09:00:00Z`). What cannot be read as either is refused (`422`).

### GET /api/workspace-milestones/{milestone_id} -- Protected

Get workspace milestone details.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/workspace-milestones/{milestone_id}
```

### PATCH /api/workspace-milestones/{milestone_id} -- Protected

Update a workspace milestone.

```bash
curl -X PATCH http://localhost:8080/api/workspace-milestones/{milestone_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"status": "closed"}'
```

One that is completed or closed is dated (`closed_at`): now, unless a date is
said. One that goes on again has no such date. An empty text takes a date away
(`"target_date": ""`); `null`, or nothing, leaves it.

### DELETE /api/workspace-milestones/{milestone_id} -- Protected

Delete a workspace milestone.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/workspace-milestones/{milestone_id}
```

### POST /api/workspace-milestones/{milestone_id}/tasks -- Protected

Add a task from any project to a workspace milestone.

```bash
curl -X POST http://localhost:8080/api/workspace-milestones/{milestone_id}/tasks \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"task_id": "uuid"}'
```

### DELETE /api/workspace-milestones/{milestone_id}/tasks/{task_id} -- Protected

Take the task off it: `204`, or `404` when the link is not there. One that is there by its plan is not linked itself.

### GET /api/workspace-milestones/{milestone_id}/progress -- Protected

Get aggregated progress across all projects.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/workspace-milestones/{milestone_id}/progress
```

**Response:**
```json
{
  "total": 12,
  "completed": 8,
  "in_progress": 2,
  "pending": 2,
  "percentage": 66.7
}
```

---

## Resources

Shared contracts, schemas, and specifications referenced by multiple projects.

### GET /api/workspaces/{slug}/resources -- Protected

List resources in a workspace.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/workspaces/e-commerce-platform/resources?resource_type=api_contract"
```

### POST /api/workspaces/{slug}/resources -- Protected

Create a shared resource.

```bash
curl -X POST http://localhost:8080/api/workspaces/e-commerce-platform/resources \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "User API",
    "resource_type": "api_contract",
    "file_path": "specs/openapi/users.yaml",
    "format": "openapi",
    "version": "1.0.0",
    "description": "User service API contract"
  }'
```

**Resource Types:** `api_contract`, `protobuf`, `graphql_schema`, `json_schema`, `database_schema`, `shared_types`, `config`, `documentation`, `other`

### GET /api/resources/{resource_id} -- Protected

Get resource details.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/resources/{resource_id}
```

### PATCH /api/resources/{resource_id} -- Protected

Update a resource.

```bash
curl -X PATCH http://localhost:8080/api/resources/{resource_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"version": "2.0.0"}'
```

### DELETE /api/resources/{resource_id} -- Protected

Delete a resource.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/resources/{resource_id}
```

### POST /api/resources/{resource_id}/projects -- Protected

Link a project to a resource as implementer or consumer.

```bash
curl -X POST http://localhost:8080/api/resources/{resource_id}/projects \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "project_id": "uuid",
    "relation": "implements"
  }'
```

**Relation Values:** `implements` (provider), `uses` (consumer)

### GET /api/resources/{resource_id}/projects -- Protected

The projects that implement it, then those that use it: `[{id, name, slug, relation}]`. One that does both is there twice.

### DELETE /api/resources/{resource_id}/projects/{relation}/{project_id} -- Protected

Take the link away, `relation` being `implements` or `uses`: `204`, or `404` when the link is not there.

---

## Components & Topology

Model deployment architecture with components and their dependencies.

### GET /api/workspaces/{slug}/components -- Protected

List components in a workspace.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/workspaces/e-commerce-platform/components?component_type=service"
```

### POST /api/workspaces/{slug}/components -- Protected

Create a deployment component.

```bash
curl -X POST http://localhost:8080/api/workspaces/e-commerce-platform/components \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "API Gateway",
    "component_type": "gateway",
    "description": "Main entry point for all API requests",
    "runtime": "kubernetes",
    "config": {"port": 8080, "replicas": 3},
    "tags": ["infrastructure", "gateway"]
  }'
```

**Component Types:** `service`, `frontend`, `worker`, `database`, `message_queue`, `cache`, `gateway`, `external`, `other`

### GET /api/components/{component_id} -- Protected

Get component details.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/components/{component_id}
```

### PATCH /api/components/{component_id} -- Protected

Update a component.

```bash
curl -X PATCH http://localhost:8080/api/components/{component_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"runtime": "docker"}'
```

### DELETE /api/components/{component_id} -- Protected

Delete a component.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/components/{component_id}
```

### POST /api/components/{component_id}/dependencies -- Protected

Add a dependency between components.

```bash
curl -X POST http://localhost:8080/api/components/{component_id}/dependencies \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "depends_on_id": "uuid",
    "protocol": "http",
    "required": true
  }'
```

### DELETE /api/components/{component_id}/dependencies/{dep_id} -- Protected

Remove a component dependency.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/components/{component_id}/dependencies/{dep_id}
```

### PUT /api/components/{component_id}/project -- Protected

Map a component to its source code project: one at most, the former is left.

```bash
curl -X PUT http://localhost:8080/api/components/{component_id}/project \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"project_id": "uuid"}'
```

### DELETE /api/components/{component_id}/project -- Protected

No project holds its code any more: `204`, or `404` when the link is not there. The next sync puts back one that was derived from the project itself.

### GET /api/workspaces/{slug}/topology -- Protected

Get full deployment topology graph.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/workspaces/e-commerce-platform/topology
```

**Response:**
```json
{
  "components": [
    {
      "id": "uuid",
      "name": "API Gateway",
      "component_type": "gateway",
      "project_name": "api-gateway",
      "dependencies": [
        {"id": "uuid", "name": "User Service", "protocol": "http", "required": true}
      ]
    }
  ]
}
```

---

## Plans

### GET /api/plans -- Protected

List all plans.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `status` | string | Comma-separated: `draft,approved,in_progress,completed,cancelled` |
| `priority_min` | integer | Minimum priority |
| `priority_max` | integer | Maximum priority |
| `search` | string | Search in title/description |

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/plans?status=in_progress&limit=10"
```

### POST /api/plans -- Protected

Create a new plan.

```bash
curl -X POST http://localhost:8080/api/plans \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Implement Feature X",
    "description": "Add new authentication system",
    "priority": 10,
    "project_id": "optional-uuid"
  }'
```

**Request Body:**
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `title` | string | Yes | Plan title |
| `description` | string | Yes | Plan description |
| `priority` | integer | No | Priority (higher = more important) |
| `project_id` | uuid | No | Associate with a project |

### GET /api/plans/{plan_id} -- Protected

Get plan details with tasks, constraints, and decisions.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}
```

**Response:**
```json
{
  "id": "uuid",
  "title": "Implement Feature X",
  "description": "...",
  "status": "in_progress",
  "priority": 10,
  "project_id": "uuid",
  "created_at": "2024-01-15T10:00:00Z",
  "tasks": [...],
  "constraints": [...],
  "decisions": [...]
}
```

### PATCH /api/plans/{plan_id} -- Protected

Update plan status.

```bash
curl -X PATCH http://localhost:8080/api/plans/{plan_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"status": "in_progress"}'
```

**Status Values:** `draft`, `approved`, `in_progress`, `completed`, `cancelled`

### DELETE /api/plans/{plan_id} -- Protected

Delete a plan, its tasks, steps and constraints. The decisions of its tasks are kept: detached from their tasks (and kept in the plan's project, when it has one), not destroyed.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}
```

### PUT /api/plans/{plan_id}/project -- Protected

Link plan to a project.

```bash
curl -X PUT http://localhost:8080/api/plans/{plan_id}/project \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"project_id": "uuid"}'
```

### DELETE /api/plans/{plan_id}/project -- Protected

Unlink plan from project.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}/project
```

### GET /api/plans/{plan_id}/next-task -- Protected

Get next available task (unblocked, highest priority).

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}/next-task
```

### GET /api/plans/{plan_id}/dependency-graph -- Protected

Get task dependency graph for visualization.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}/dependency-graph
```

**Response:**
```json
{
  "nodes": [
    {"id": "uuid", "title": "Task 1", "status": "completed", "priority": 10}
  ],
  "edges": [
    {"from": "uuid1", "to": "uuid2"}
  ]
}
```

`from` waits for `to`.

### GET /api/plans/{plan_id}/critical-path -- Protected

Get longest dependency chain.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}/critical-path
```

**Response:**
```json
{
  "tasks": [
    {"id": "uuid", "title": "Task 1", "status": "completed"},
    {"id": "uuid", "title": "Task 2", "status": "pending"}
  ],
  "length": 2
}
```

---

## Tasks

### GET /api/tasks -- Protected

List all tasks across plans.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `plan_id` | uuid | Filter by plan |
| `status` | string | Comma-separated: `pending,in_progress,blocked,completed,failed` |
| `priority_min` | integer | Minimum priority |
| `priority_max` | integer | Maximum priority |
| `tags` | string | Comma-separated tags |
| `assigned_to` | string | Filter by assignee |

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/tasks?status=in_progress&assigned_to=agent-1"
```

### POST /api/plans/{plan_id}/tasks -- Protected

Add a task to a plan.

```bash
curl -X POST http://localhost:8080/api/plans/{plan_id}/tasks \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Implement login",
    "description": "Add JWT-based authentication",
    "priority": 9,
    "tags": ["backend", "security"],
    "acceptance_criteria": ["Tests pass", "Docs updated"],
    "affected_files": ["src/auth.rs"],
    "dependencies": ["task-uuid-1"]
  }'
```

**Request Body:**
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `title` | string | No | Short title |
| `description` | string | Yes | Detailed description |
| `priority` | integer | No | Priority (higher = more important) |
| `tags` | string[] | No | Categorization tags |
| `acceptance_criteria` | string[] | No | Completion conditions |
| `affected_files` | string[] | No | Files that the task touches, from the directory of its project: its agent is told what is known of them |
| `dependencies` | uuid[] | No | Task UUIDs this depends on |

### GET /api/tasks/{task_id} -- Protected

Get task details.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/tasks/{task_id}
```

### GET /api/tasks/{task_id}/plan -- Protected

The plan a task belongs to, and its project: `{ "task_id", "plan_id",
"plan_title", "project": { "id", "name", "slug" } }`, without `project` when
the plan has none. `404` when the task is unknown or belongs to no plan. The MCP `task(action: "enrich")` uses it to
default its `plan_id`.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/tasks/{task_id}/plan
```

### PATCH /api/tasks/{task_id} -- Protected

Update a task.

```bash
curl -X PATCH http://localhost:8080/api/tasks/{task_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "status": "in_progress",
    "assigned_to": "agent-1"
  }'
```

**Updatable Fields:** `status`, `assigned_to`, `priority`, `tags`

**Status Values:** `pending`, `in_progress`, `blocked`, `completed`, `failed`

### DELETE /api/tasks/{task_id} -- Protected

Delete a task and its steps. Its decisions are NOT deleted: the `INFORMED_BY` link to the task is removed, and the decision and its `AFFECTS` stay (kept in the task's project, when it has one).

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/tasks/{task_id}
```

Response fields: `steps_deleted`, `detached_decision_ids` (the decisions that survive, now without this task), and `decisions_deleted` / `deleted_decision_ids` (kept for compatibility, always `0` / `[]`).

### POST /api/tasks/{task_id}/dependencies -- Protected

Add dependencies to a task: the tasks it will wait for. `404` when one of them
is unknown, `400` when the task would wait for itself, or for one that already
waits for it.

```bash
curl -X POST http://localhost:8080/api/tasks/{task_id}/dependencies \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"depends_on": ["uuid1", "uuid2"]}'
```

### DELETE /api/tasks/{task_id}/dependencies/{dep_id} -- Protected

Remove a dependency.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/tasks/{task_id}/dependencies/{dep_id}
```

### GET /api/tasks/{task_id}/blockers -- Protected

Get tasks blocking this task (uncompleted dependencies).

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/tasks/{task_id}/blockers
```

### GET /api/tasks/{task_id}/blocking -- Protected

Get tasks blocked by this task.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/tasks/{task_id}/blocking
```

---

## Delegation -- Protected

### POST /api/plans/{plan_id}/tasks/{task_id}/delegate

Give a task of a plan to an agent: a session of its own opens with the prompt of the task, and works
behind the answer (`202`).

```bash
curl -X POST http://localhost:8080/api/plans/$PLAN/tasks/$TASK/delegate \
  -H "Authorization: Bearer <token>" -H "Content-Type: application/json" \
  -d '{ "cwd": "/home/me/projects/my-app" }'
```

| Field | Description |
|-------|-------------|
| `cwd` | Where the agent works |
| `project_slug` | The project of its session |
| `provider`, `model`, `task_class` | The engine that somebody wants for this task; the server chooses without them |
| `custom_sections` | What to add to the prompt |
| `parent_session_id` | The conversation that delegates, for a person: one of their own, or one that has no owner. That of an agent is read from its token |
| `execution_place` | `project` (as usual), or `ephemeral_worktree`: a git worktree of its own, once a person said yes |

**Response (202):** `session_id`, `task_id`, `plan_id`, `prompt_preview`. The session that delegated is
told when it ends; what it did is on the `AgentExecution` of the task.

`404`: no such task in this plan. `409`: the task is already being delegated. `403`: what the caller
asks is wider than what they may do themselves. A session that cannot open says why, with a stable `code`.

### Execution places

With `execution_place: "ephemeral_worktree"`, nothing opens yet: the answer is `confirmation_required`,
with the path where the task would write. Only the person who is in front of the conversation can say
yes, by naming that path; an agent's token is refused.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/execution-places?status=pending` | Those that wait for the person who asks |
| GET | `/api/execution-places/{placement_id}` | One of theirs |
| POST | `/api/execution-places/{placement_id}/confirm` | `{ "path": "…" }`: the worktree is made, and the session opens in it (`202`) |
| POST | `/api/execution-places/{placement_id}/reject` | Nothing is made |
| GET | `/api/tasks/{task_id}/execution-places` | What became of the places of a task, from the first |

---

## Task Context

### GET /api/plans/{plan_id}/tasks/{task_id}/context -- Protected

All that is known of a task, for the agent that does it: the task, its steps, the constraints of its plan, the decisions
already made, its notes and those of its plan, code that looks like it, past decisions about something close. And of each
file that the task names (`affected_files`), where the graph has it, what it declares, what depends on it, its notes and
the decisions in force that affect it. A file that the graph does not have is told as the task names it, with no language.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}/tasks/{task_id}/context
```

**Response** (`task` and lists shortened):
```json
{
  "task": {"title": "Take one lock"},
  "steps": [], "constraints": [], "decisions": [], "notes": [],
  "target_files": [
    {
      "path": "/home/me/app/src/lock.rs", "language": "rust",
      "symbols": ["until_free", "Lock"],
      "dependent_files": ["/home/me/app/src/start.rs"], "dependencies": [],
      "notes": [{"note_type": "gotcha", "content": "The lock is not fair", "relevance_score": 1.0}],
      "decisions": []
    }
  ],
  "similar_code": [], "related_decisions": []
}
```

A task that keeps failing (`frustration_score` of 0.3 and more) is looked around further, and `frustration_signals` says
what to do about it. A task that the plan does not have is a 404, here and below.

### GET /api/plans/{plan_id}/tasks/{task_id}/prompt -- Protected

The same in words (`{"prompt": "..."}`), for an agent that works by itself: it ends with what to do when the task is done.
Files are told from the directory of the project: an agent may work in a copy of it.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}/tasks/{task_id}/prompt
```

`POST /api/plans/{plan_id}/tasks/{task_id}/build_prompt` (`{"custom_sections": ["..."]}`) gives it section by section
(`sections`: a `type` and its `content`) and whole (`rendered`), with your own sections.

### POST /api/plans/{plan_id}/tasks/{task_id}/enrich -- Protected

Keeps the prompt that a run would send now on the task (`prompt_cache`), to be looked at before the run. The run builds it
again, with what was learnt since. It goes when the task or its steps change.
`POST /api/plans/{plan_id}/enrich` does it for all the tasks of a plan that are not done, and says how many it prepared
(`total_tasks`, `already_done`, `enriched`, `failed`, `errors`).

---

## Steps

### GET /api/tasks/{task_id}/steps -- Protected

List steps for a task.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/tasks/{task_id}/steps
```

### POST /api/tasks/{task_id}/steps -- Protected

Add a step to a task.

```bash
curl -X POST http://localhost:8080/api/tasks/{task_id}/steps \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "description": "Setup JWT library",
    "verification": "Can generate tokens"
  }'
```

### GET /api/steps/{step_id} -- Protected

Get a step by ID.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/steps/{step_id}
```

### PATCH /api/steps/{step_id} -- Protected

Update step status.

```bash
curl -X PATCH http://localhost:8080/api/steps/{step_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"status": "completed"}'
```

**Status Values:** `pending`, `in_progress`, `completed`, `skipped`

### DELETE /api/steps/{step_id} -- Protected

Delete a step.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/steps/{step_id}
```

### GET /api/tasks/{task_id}/steps/progress -- Protected

Get step completion progress.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/tasks/{task_id}/steps/progress
```

**Response:**
```json
{
  "completed": 3,
  "total": 5,
  "percentage": 60.0
}
```

---

## Constraints

### GET /api/plans/{plan_id}/constraints -- Protected

List plan constraints.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}/constraints
```

### POST /api/plans/{plan_id}/constraints -- Protected

Add a constraint.

```bash
curl -X POST http://localhost:8080/api/plans/{plan_id}/constraints \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "constraint_type": "security",
    "description": "No plaintext passwords",
    "severity": "critical"
  }'
```

**Constraint Types:** `performance`, `security`, `compatibility`, `style`, `testing`, `other`

**Severity Levels:** `low`, `medium`, `high`, `critical`

### GET /api/constraints/{constraint_id} -- Protected

Get constraint details.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/constraints/{constraint_id}
```

### PATCH /api/constraints/{constraint_id} -- Protected

Update a constraint.

```bash
curl -X PATCH http://localhost:8080/api/constraints/{constraint_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"description": "Updated constraint description"}'
```

**Updatable Fields:** `description`, `constraint_type`, `enforced_by`

### DELETE /api/constraints/{constraint_id} -- Protected

Delete a constraint.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/constraints/{constraint_id}
```

---

## Decisions

### POST /api/tasks/{task_id}/decisions -- Protected

Record a decision.

```bash
curl -X POST http://localhost:8080/api/tasks/{task_id}/decisions \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "description": "Use JWT for authentication",
    "rationale": "Stateless, better for horizontal scaling",
    "alternatives": ["Session cookies", "OAuth tokens"],
    "chosen_option": "JWT with refresh tokens"
  }'
```

### GET /api/decisions/{decision_id} -- Protected

Get decision details.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/decisions/{decision_id}
```

### PATCH /api/decisions/{decision_id} -- Protected

Update a decision.

```bash
curl -X PATCH http://localhost:8080/api/decisions/{decision_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"rationale": "Updated rationale"}'
```

**Updatable Fields:** `description`, `rationale`, `chosen_option`

### DELETE /api/decisions/{decision_id} -- Protected

Delete a decision.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/decisions/{decision_id}
```

### GET /api/decisions/search -- Protected

Search past decisions.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/decisions/search?q=authentication&limit=10"
```

---

## Releases

### GET /api/projects/{project_id}/releases -- Protected

List releases for a project.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/projects/{project_id}/releases?status=planned"
```

### POST /api/projects/{project_id}/releases -- Protected

Create a release.

```bash
curl -X POST http://localhost:8080/api/projects/{project_id}/releases \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "version": "1.0.0",
    "title": "Initial Release",
    "description": "First production release",
    "target_date": "2024-03-01"
  }'
```

A date is a day (`2024-03-31`: when it begins, in UTC) or a moment
(`2024-03-31T09:00:00Z`). What cannot be read as either is refused (`422`).

### GET /api/releases/{release_id} -- Protected

Get release details with tasks and commits.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/releases/{release_id}
```

### PATCH /api/releases/{release_id} -- Protected

Update a release.

```bash
curl -X PATCH http://localhost:8080/api/releases/{release_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"status": "released", "released_at": "2024-03-01T12:00:00Z"}'
```

**Status Values:** `planned`, `in_progress`, `released`, `cancelled`. One that is
released is dated (`released_at`): now, unless a date is said. One that is not
released any more has no such date. An empty text takes a date away
(`"target_date": ""`); `null`, or nothing, leaves it.

### DELETE /api/releases/{release_id} -- Protected

Delete a release.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/releases/{release_id}
```

### POST /api/releases/{release_id}/tasks -- Protected

Add task to release.

```bash
curl -X POST http://localhost:8080/api/releases/{release_id}/tasks \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"task_id": "uuid"}'
```

### DELETE /api/releases/{release_id}/tasks/{task_id} -- Protected

Take the task off it: `204`, or `404` when the link is not there.

### POST /api/releases/{release_id}/commits -- Protected

Add commit to release. It has to be created first (`POST /api/commits`).

```bash
curl -X POST http://localhost:8080/api/releases/{release_id}/commits \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"commit_hash": "<its whole hash>"}'
```

---

## Milestones

### GET /api/projects/{project_id}/milestones -- Protected

List milestones for a project.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/projects/{project_id}/milestones?status=open"
```

### POST /api/projects/{project_id}/milestones -- Protected

Create a milestone.

```bash
curl -X POST http://localhost:8080/api/projects/{project_id}/milestones \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "title": "MVP Complete",
    "description": "Minimum viable product ready",
    "target_date": "2024-02-15"
  }'
```

A date is a day (`2024-03-31`: when it begins, in UTC) or a moment
(`2024-03-31T09:00:00Z`). What cannot be read as either is refused (`422`).

### GET /api/milestones/{milestone_id} -- Protected

Get milestone details with tasks.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/milestones/{milestone_id}
```

### PATCH /api/milestones/{milestone_id} -- Protected

Update a milestone.

```bash
curl -X PATCH http://localhost:8080/api/milestones/{milestone_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"status": "closed"}'
```

**Status Values:** `planned`, `open`, `in_progress`, `completed`, `closed`. One
that is completed or closed is dated (`closed_at`): now, unless a date is said.
One that goes on again has no such date. An empty text takes a date away
(`"target_date": ""`); `null`, or nothing, leaves it.

### DELETE /api/milestones/{milestone_id} -- Protected

Delete a milestone.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/milestones/{milestone_id}
```

### POST /api/milestones/{milestone_id}/tasks -- Protected

Add task to milestone.

```bash
curl -X POST http://localhost:8080/api/milestones/{milestone_id}/tasks \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"task_id": "uuid"}'
```

### DELETE /api/milestones/{milestone_id}/tasks/{task_id} -- Protected

Take the task off it: `204`, or `404` when the link is not there. One that is there by its plan is not linked itself.

### GET /api/milestones/{milestone_id}/progress -- Protected

Get milestone completion progress.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/milestones/{milestone_id}/progress
```

---

## Commits

### POST /api/commits -- Protected

Register a commit.

```bash
curl -X POST http://localhost:8080/api/commits \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "hash": "abc123def456",
    "message": "feat: add authentication",
    "author": "Developer",
    "files_changed": ["src/auth.rs", "src/lib.rs"]
  }'
```

### GET /api/tasks/{task_id}/commits -- Protected

Get commits linked to a task.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/tasks/{task_id}/commits
```

### POST /api/tasks/{task_id}/commits -- Protected

Link commit to task. It has to be created first (`POST /api/commits`).

```bash
curl -X POST http://localhost:8080/api/tasks/{task_id}/commits \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"commit_hash": "<its whole hash>"}'
```

### DELETE /api/tasks/{task_id}/commits/{commit_sha} -- Protected

Unlink them: `204`, or `404` when the link is not there. The commit stays.

### GET /api/plans/{plan_id}/commits -- Protected

Get commits linked to a plan.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/plans/{plan_id}/commits
```

### POST /api/plans/{plan_id}/commits -- Protected

Link commit to plan. It has to be created first (`POST /api/commits`).

```bash
curl -X POST http://localhost:8080/api/plans/{plan_id}/commits \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"commit_hash": "<its whole hash>"}'
```

### DELETE /api/plans/{plan_id}/commits/{commit_sha} -- Protected

Unlink them: `204`, or `404` when the link is not there. The commit stays.

---

## Code Exploration

In these routes `project_slug` keeps the answer to a project, and a path that does not start from the root is from the
directory of this project. Without a project, it names the one file whose path ends with it: 400 when several do.

### GET /api/code/search -- Protected

The files that answer the best to a few words. `query` (or `q`) is asked for. `limit` is 10 when it is not said, 100 at
most; `language`; `project_slug`, or `workspace_slug` for all its projects; `path_prefix` for the files under a
directory.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/search?q=error+handling&limit=10&language=rust"
```

**Response:**
```json
{
  "hits": [
    {
      "document": {
        "id": "…",
        "path": "/home/me/app/src/error.rs",
        "language": "rust",
        "symbols": ["AppError", "handle_error"],
        "docstrings": "What the API answers when it fails.",
        "signatures": ["pub fn handle_error(e: AppError) -> Response"],
        "imports": ["axum::response::Response"],
        "project_id": "…",
        "project_slug": "app"
      },
      "score": 0.95
    }
  ],
  "ranked": {"items": [], "total_candidates": 1, "score_range": [0.95, 0.95], "natural_clusters": []}
}
```

`ranked` holds the same files, with how far each is from the next.

### GET /api/code/symbols/{file_path} -- Protected

What a file holds. 404 when the graph has no such file.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/symbols/src%2Flib.rs?project_slug=my-project"
```

**Response:**
```json
{
  "path": "/home/me/app/src/lib.rs",
  "language": "rust",
  "functions": [
    {
      "name": "main",
      "signature": "fn main() -> Result<()>",
      "line": 15,
      "is_async": true,
      "is_public": false,
      "complexity": 3,
      "docstring": null
    }
  ],
  "structs": [{"name": "Config", "line": 4, "is_public": true, "docstring": null}],
  "traits": ["Store"],
  "enums": ["Level"],
  "imports": ["std::io"]
}
```

### GET /api/code/references -- Protected

Where a symbol is called or imported, and who imports the files that declare it: `{references, ranked}`. In `ranked`,
the calls come first, then the imports of the symbol, then those of its files.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/references?symbol=AppState&limit=20"
```

### GET /api/code/dependencies/{file_path} -- Protected

What a file imports, the files that import it, and those that a change to it may reach, three imports away at most. 404
when the graph has no such file.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/dependencies/src%2Flib.rs?project_slug=my-project"
```

**Response:**
```json
{
  "imports": [{"path": "/home/me/app/src/config.rs", "language": "rust"}],
  "imported_by": [{"path": "/home/me/app/src/main.rs", "language": "rust"}],
  "impact_radius": ["/home/me/app/src/main.rs", "/home/me/app/tests/run.rs"]
}
```

### GET /api/code/callgraph -- Protected

Who calls a function, and what it calls, up to `depth` calls away (2 when it is not said, 5 at most). `direction` is
`callers`, `callees` or `both`. `caller_details` and `callee_details` are those one call away, with how sure the analysis
is of each. `defined_in` says where the functions of this name are. 404 when there is none.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/callgraph?function=handle_request&depth=2&direction=both"
```

### GET /api/code/impact -- Protected

What a change may touch: a file (`target_type=file`, when it is not said) or a function, by its name
(`target_type=function`). `profile` is the name of an analysis profile, or its identifier: how much each thing weighs in
the risk. 404 for a file or a function that the graph does not have: that nothing depends on it would be believed.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/impact?target=src/models/user.rs&project_slug=my-project"
```

**Response:**
```json
{
  "target": "/home/me/app/src/models/user.rs",
  "directly_affected": ["/home/me/app/src/handlers/user.rs"],
  "transitively_affected": ["/home/me/app/src/handlers/user.rs", "/home/me/app/tests/user.rs"],
  "test_files_affected": ["/home/me/app/tests/user.rs"],
  "caller_count": 1,
  "risk_level": "medium",
  "suggestion": "Run tests in: /home/me/app/tests/user.rs. Consider reviewing: /home/me/app/src/handlers/user.rs",
  "affected_communities": ["users"],
  "betweenness_score": 0.12,
  "risk_formula": "betweenness=0.12 (moderate bridge), 1/5 communities affected, 1 callers → score=0.25",
  "affecting_decisions": [],
  "ranked_affected": {"items": [], "total_candidates": 2, "score_range": [0.33, 1.0], "natural_clusters": []},
  "confidence": {"score": 0.4, "basis": "graph_density", "sample_size": 6}
}
```

`transitively_affected` goes three steps away, the first ones included. The communities, the betweenness and the formula
are there once the graph has been analysed; `affecting_decisions` when something was decided about the file, or about the
first ones that depend on it.

### GET /api/code/impact/multi -- Protected

The same question to five signals, weighed by a profile (`default` when none is named): what depends on the file, what
changes with it, what is close to it in the graph, how much is known of it, and how much it counts. `project_slug` is
asked for. `ranked.items` gives each file with what each signal says of it, the most likely to be touched first.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/impact/multi?target=src/models/user.rs&project_slug=my-project"
```

### GET /api/code/bridge -- Protected

What links two files of a project, or two functions by their identifiers: the nodes and the edges between `source` and
`target`, up to `max_hops` away (3 when it is not said, 5 at most), and the `top_bottlenecks` nodes that the most ways go
through. 404 when nothing links them.

### POST /api/code/plan-implementation -- Protected

The phases of a change that is told in words: what to modify, in which order, with which tests and at which risk.

```bash
curl -X POST http://localhost:8080/api/code/plan-implementation \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"project_slug": "my-project", "description": "Hold two locks", "entry_points": ["src/lock.rs"]}'
```

`scope` is `file`, `module` or `project`. With `auto_create_plan`, the plan is written with its tasks and their steps, and
the answer gives its `plan_id`.

### GET /api/code/architecture -- Protected

How the code is laid out: of a project (`project_slug`), of those of a workspace (`workspace_slug`), or of all of them.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/architecture?project_slug=my-project"
```

**Response:**
```json
{
  "total_files": 120,
  "languages": [{"language": "rust", "file_count": 118, "function_count": 2140, "struct_count": 310}],
  "modules": [{"path": "src/api", "files": 24, "functions": 412}],
  "key_files": [{"path": "/home/me/app/src/lib.rs", "imports": 4, "dependents": 61, "pagerank": 0.08}],
  "orphan_files": ["/home/me/app/scripts/old.rs"],
  "total_orphan_files": 1,
  "communities": [{"id": 3, "label": "api", "file_count": 31, "key_files": ["…"]}]
}
```

The 50 largest modules, named from the directory of their project; the 50 first files that import nothing, that nothing
imports and that hold no function; the 10 files that the others lean on the most.

### GET /api/code/communities -- Protected

The groups of files that lean on one another more than on the rest, the largest first: those of `min_size` files or more
(2 when it is not said). There are none until the graph of the project has been analysed, and the answer says so.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/communities?project_slug=my-project"
```

**Response:**
```json
{
  "communities": [
    {"id": 3, "label": "api", "size": 31, "key_files": ["/home/me/app/src/api/mod.rs"], "unique_fingerprints": 12}
  ],
  "total_files": 31,
  "community_count": 1
}
```

`POST /api/code/communities/enrich` (`{"project_slug": "my-project"}`) finds them again, with the files of each and its
`cohesion`: from 1, a group that nothing links to the rest, to 0.

### GET /api/code/health -- Protected

The state of the code of a project: the functions that too many others call (`god_function_threshold`, 10 when it is not
said), the files that nothing is linked to, the cycles of imports, the breaches of the rules of the topology, the files
that change the most, those that the least is known of, the risks, the balance of its notes.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/health?project_slug=my-project"
```

The first ten functions and the first twenty files are told; `god_function_count` and `orphan_file_count` say how many
there are. A section that could not be computed is `null`, and the others are there: an empty list says that there is
nothing to tell.

### GET /api/code/node-importance -- Protected

How much a file, or a function (`node_type=function`), counts in its project: `node_path` is the path of the one, or the
name of the other. `risk_level` places it among those of its kind.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/node-importance?project_slug=my-project&node_path=src/lib.rs"
```

**Response:**
```json
{
  "node": "/home/me/app/src/lib.rs",
  "node_type": "file",
  "risk_level": "high",
  "summary": "/home/me/app/src/lib.rs has high centrality — changes may have wide impact",
  "metrics": {
    "pagerank": 0.08, "betweenness": 0.01, "clustering_coefficient": 0.2, "community_id": 3,
    "in_degree": 61, "out_degree": 4
  },
  "fabric_metrics": {"fabric_pagerank": 0.07},
  "percentiles": {"pagerank_p80": 0.01, "pagerank_p95": 0.03, "betweenness_p80": 0.02, "betweenness_p95": 0.05}
}
```

`in_degree` is how many files import it, or how many functions call it; `out_degree`, how many it imports, or calls.

### GET /api/code/hotspots, /knowledge-gaps, /risk-assessment -- Protected

The files of a project that change the most, those that the least is known of, and those that it is the riskiest to change:
the first `limit` ones (20 when it is not said), of `total_files`.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/risk-assessment?project_slug=my-project&limit=5"
```

**Response:**
```json
{
  "risk_files": [
    {
      "path": "/home/me/app/src/lib.rs", "risk_score": 0.81, "risk_level": "critical",
      "factors": {"pagerank": 1.0, "churn": 0.9, "knowledge_gap": 1.0, "betweenness": 0.4}
    }
  ],
  "summary": {
    "avg_risk_score": 0.22, "critical_count": 1, "high_count": 6, "medium_count": 30, "low_count": 83
  },
  "total_files": 120,
  "limit": 5
}
```

`hotspots` gives `{path, commit_count, total_churn, co_change_count, churn_score}`, and `knowledge_gaps`
`{path, note_count, decision_count, knowledge_density}`. The risk takes the scores that the last upkeep wrote on the files.

### GET /api/code/homeostasis, /structural-drift -- Protected

How far what is known of a project is from its balance (`ratios`, `pain_score`, `recommendations`), and the files that no
longer look like those of their community: further than `warning_threshold` from it (1.5 when it is not said), or than
`critical_threshold` (3).

### GET /api/code/processes -- Protected

The chains of calls that go through the code of a project, the longest first: `{processes, total}`. `POST
/api/code/processes/detect` (`{"project_slug": "my-project"}`) finds them again from the functions that nothing calls.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/processes/detail?process_id=<id>"
```

`/api/code/processes/detail` gives one with its steps in their order (`function_id`, `name`, `file_path`, `order`), and
`/api/code/entry-points` the functions that nothing calls and that call others, the first `limit` ones (50 when it is not
said).

### GET /api/code/topology/check -- Protected

What breaks the rules that the code of a project is held to, the worst first.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/topology/check?project_slug=my-project"
```

**Response:**
```json
{
  "project_id": "550e8400-e29b-41d4-a716-446655440000",
  "rules_checked": 2,
  "violations": [
    {
      "rule_id": "…", "rule_description": "The store knows nothing of the API", "rule_type": "must_not_import",
      "violator_path": "/home/me/app/src/store/mod.rs", "target_path": "/home/me/app/src/api/mod.rs",
      "severity": "error", "violation_score": 1.0,
      "details": "/home/me/app/src/store/mod.rs IMPORTS /home/me/app/src/api/mod.rs (forbidden by rule)"
    }
  ],
  "error_count": 1,
  "warning_count": 0,
  "timing_ms": 12
}
```

`POST /api/code/topology/check-file` (`{project_slug, file_path, new_imports}`) says which rules a file would break with
these imports, before it is written.

### POST /api/code/topology/rules -- Protected

Holds the code of a project to a rule.

```bash
curl -X POST http://localhost:8080/api/code/topology/rules \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "project_slug": "my-project",
    "rule_type": "must_not_import",
    "source_pattern": "src/store/**",
    "target_pattern": "src/api/**",
    "description": "The store knows nothing of the API"
  }'
```

`rule_type` is `must_not_import`, `must_not_call`, `max_distance`, `max_fan_out` or `no_circular`. A distance and a number
of imports have a `threshold` (2 and 20 when it is not said); without a `target_pattern`, the rule is about every file. A
pattern names files from the directory of the project, or by their whole path. `severity` is `error`, when it is not said,
or `warning`.

`GET` lists the rules of a project (`project_slug`); `DELETE /api/code/topology/rules/{rule_id}` takes one away, and
answers 404 when it is not there.

### GET /api/code/context-card, /fingerprint -- Protected

What the last analysis measured of a file (`path`, `project_slug`): its card, with how central it is, its community, its
imports and its calls both ways and the files that change with it; or its fingerprint, 17 numbers that compare from a
project to another, each with its name. `POST /api/code/context-cards/refresh` (`{project_slug}`) asks for the analysis
again.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/context-card?project_slug=my-project&path=src/lib.rs"
```

A file that the graph does not have is a 404; one that was not analysed yet says so, with `error: "no_context_card"`.

### POST /api/code/structural-twins -- Protected

The files of a project that look the most like one: by their surroundings in the graph, their name and their size.

```bash
curl -X POST http://localhost:8080/api/code/structural-twins \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"project_slug": "my-project", "file_path": "src/api/users.rs", "top_n": 3}'
```

**Response:**
```json
{
  "file_path": "/home/me/app/src/api/users.rs",
  "twins": [
    {
      "file_path": "/home/me/app/src/api/orders.rs", "similarity": 0.94,
      "signals": {"fingerprint_similarity": 0.99, "wl_hash_match": 1.0, "name_similarity": 0.7, "size_similarity": 0.98}
    }
  ],
  "total": 119,
  "returned": 1,
  "method": "fingerprint_v2"
}
```

`POST /api/code/structural-twins/cross-project` (`{workspace_slug, source_project_slug, file_path, top_n}`) looks for them
in the other projects of a workspace, among the files of the same language: each twin says its `project_slug` and its
`project_name`.

### POST /api/code/structural-profile, /structural-clusters -- Protected

How far a file is from the most central ones of its project (`{project_slug, file_path}`: `dna`), and the files of a
project by the place that this gives them (`{project_slug, n_clusters}`, 5 when it is not said).

### GET /api/code/isomorphic, /structural-templates -- Protected

The files of a project that have the same surroundings, together: groups of `min_group_size` files (2 when it is not
said); and the shapes that it repeats `min_occurrences` times (3 when it is not said), each with five examples and what
they share.

### POST /api/code/predict-links -- Protected

The links that a project lacks the most plausibly: the pairs of files that have neighbours in common, weighed by these
neighbours, how often the two change together, how near they are and how alike.

```bash
curl -X POST http://localhost:8080/api/code/predict-links \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"project_slug": "my-project", "top_n": 5, "min_plausibility": 0.4}'
```

`POST /api/code/link-plausibility` (`{project_slug, source, target}`) says it of two files.

### POST /api/code/stress-test-node, -edge, -cascade -- Protected

What would come of losing a file (`{project_slug, target_id}`), of losing an import (`{project_slug, from_id, to_id}`),
or of losing a file and then all those that nothing else imports, step after step (`{project_slug, target_id,
max_iterations}`). Nothing is written.

```bash
curl -X POST http://localhost:8080/api/code/stress-test-node \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"project_slug": "my-project", "target_id": "src/lib.rs"}'
```

**Response:**
```json
{
  "target": "/home/me/app/src/lib.rs",
  "mode": "node_removal",
  "resilience_score": 0.97,
  "orphaned_nodes": 4,
  "blast_radius": 4,
  "cascade_depth": 0,
  "components_before": 2,
  "components_after": 6,
  "critical_edges": []
}
```

`POST /api/code/find-bridges` (`{project_slug}`) gives the imports that alone hold two parts of the code together, as
`[importer, imported]`. An import that is not there is a 404.

### POST /api/code/similar -- Protected

The files that a piece of code looks like the most.

```bash
curl -X POST http://localhost:8080/api/code/similar \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"snippet": "async fn handle_error", "limit": 5, "project_slug": "my-project"}'
```

### GET /api/code/trait-impls -- Protected

The types that implement a trait: `{trait_name, is_external, source, implementors}`.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/trait-impls?trait_name=Handler&project_slug=my-project"
```

### GET /api/code/type-traits -- Protected

The traits that a type implements: `{type_name, traits}`.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/type-traits?type_name=AppState"
```

### GET /api/code/impl-blocks -- Protected

The `impl` blocks of a type, with their methods: `{type_name, impl_blocks}`.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/code/impl-blocks?type_name=Orchestrator"
```

### GET /api/code/class-hierarchy -- Protected

What a class extends and what extends it: `{type_name, parents, children}`, up to `max_depth` away (10 when it is not
said, 20 at most).

### GET /api/code/subclasses -- Protected

All that extends `class_name`, near or far: `{class_name, subclasses, total}`.

### GET /api/code/interface-implementors -- Protected

The classes that implement `interface_name`: `{interface_name, implementors, total}`.

---

## Feature Graphs

The part of the code of a project that makes a feature.

### GET /api/feature-graphs -- Protected

The feature graphs (`{"feature_graphs": [...], "count": 2, "total": 12}`): of a project (`project_id`), of all the projects of a
workspace (`workspace_slug`), or all of them when neither is told. Each says how much it includes (`entity_count`). `count` is how
many are answered, `total` how many there are. `search`: words of the name, of the description or of the entry function.
`sort_by`: `updated_at` (the last changed first, as it is when nothing is told), `name` or `entities`. `limit` (at most 100) and
`offset` ask for a page; without `limit`, all of them.

### POST /api/feature-graphs -- Protected

`{name, description?, project_id}`: one to fill by hand. `404` when there is no such project.

### POST /api/feature-graphs/auto-build -- Protected

`{name, description?, project_id, entry_function, depth?, include_relations?, filter_community?}`: what surrounds a function. That is what it calls and what calls it, as far as `depth` (2, 5 at most); their files, the types of these and the traits that they implement; the files that these import. It stays in the community of the function unless `filter_community` is `false`. `include_relations` follows only some of `imports`, `implements_trait` and `implements_for`. `404` when the project has no function of this name.

It is built again, as it was asked, each time the code of its project was read and analysed.

### GET /api/feature-graphs/{id} -- Protected

Its `entities`, each with its `role`, and with its `signature`, `docstring`, `file_path`, `line_start`, `visibility` and `importance_score` when the code says them; the `relations` between them. `DELETE` answers `{deleted}`.

### POST /api/feature-graphs/{id}/entities -- Protected

`{entity_type, entity_id, role?}`: a `file` by its path, from the root or from the directory of the project; a `function`, `struct`, `trait` or `enum` by its name. Added again, it keeps its role when none is said. `404` when the code of the project has no such entity.

### DELETE /api/feature-graphs/{id}/entities/{entity_type}/{entity_id} -- Protected

Take it out: `204`, or `404` when it is not included. The path of a file is encoded (`src%2Flib.rs`), from the root of the project or whole.

### GET /api/feature-graphs/{id}/statistics -- Protected

How many entities of each kind and role, how it holds together (`cohesion`), how much it leans on the rest (`coupling`), where one enters it and leaves it. `GET /api/feature-graphs/compare?id_a=&id_b=` says what two share, and `GET /api/feature-graphs/{id}/overlapping?min_overlap=0.1` which others of its project share something with it.

---

## Notes

Knowledge Notes capture contextual knowledge about your codebase. See the [Knowledge Notes Guide](../guides/knowledge-notes.md) for detailed usage.

### GET /api/notes -- Protected

List notes with filters and pagination.

**Query Parameters:**
| Parameter | Type | Description |
|-----------|------|-------------|
| `project_id` | string | Filter by project UUID |
| `note_type` | string | `guideline`, `gotcha`, `pattern`, `context`, `tip`, `observation`, `assertion` |
| `status` | string | Comma-separated: `active,needs_review,stale,obsolete,archived` |
| `importance` | string | `critical`, `high`, `medium`, `low` |
| `tags` | string | Comma-separated tags |
| `search` | string | Search in content |
| `min_staleness` | number | Min staleness score (0.0-1.0) |
| `max_staleness` | number | Max staleness score (0.0-1.0) |
| `limit` | integer | Max items (default 50) |
| `offset` | integer | Items to skip |

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/notes?note_type=guideline&status=active&limit=20"
```

### POST /api/notes -- Protected

Create a new note.

```bash
curl -X POST http://localhost:8080/api/notes \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "project_id": "uuid",
    "note_type": "gotcha",
    "content": "Do not use unwrap() in async contexts",
    "importance": "high",
    "tags": ["async", "error-handling"]
  }'
```

**Note Types:** `guideline`, `gotcha`, `pattern`, `context`, `tip`, `observation`, `assertion`

**Importance Levels:** `critical`, `high`, `medium`, `low`

### GET /api/notes/{note_id} -- Protected

Get note details.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/notes/{note_id}
```

### PATCH /api/notes/{note_id} -- Protected

Update a note.

```bash
curl -X PATCH http://localhost:8080/api/notes/{note_id} \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "Updated content",
    "importance": "critical"
  }'
```

**Updatable Fields:** `content`, `importance`, `status`, `tags`

### DELETE /api/notes/{note_id} -- Protected

Delete a note.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/notes/{note_id}
```

### GET /api/notes/search -- Protected

Semantic search across notes.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/notes/search?q=error+handling&limit=10"
```

**Response:**
```json
{
  "hits": [
    {
      "id": "uuid",
      "content": "Always wrap errors with context...",
      "note_type": "guideline",
      "importance": "high",
      "score": 0.95
    }
  ]
}
```

### GET /api/notes/context -- Protected

Get contextual notes for an entity (direct + propagated through graph).

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/notes/context?entity_type=file&entity_id=src/auth/jwt.rs&max_depth=2"
```

**Response:**
```json
{
  "direct_notes": [
    {
      "id": "uuid",
      "note_type": "guideline",
      "content": "All JWT operations must use configured secret",
      "importance": "high",
      "relevance_score": 1.0
    }
  ],
  "propagated_notes": [
    {
      "note": {...},
      "source_entity": "src/auth/mod.rs",
      "relevance_score": 0.7,
      "propagation_path": ["CONTAINS", "auth/mod.rs"]
    }
  ]
}
```

### GET /api/notes/propagated -- Protected

Get notes propagated through the graph (not directly attached to the entity).

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/notes/propagated?entity_type=function&entity_id=validate_token&max_depth=3"
```

### GET /api/notes/needs-review -- Protected

Get notes needing human review (stale or needs_review status).

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/notes/needs-review
```

### POST /api/notes/update-staleness -- Protected

Recalculate staleness scores for all notes.

```bash
curl -X POST -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/notes/update-staleness
```

### POST /api/notes/{note_id}/confirm -- Protected

Confirm a note is still valid (resets staleness).

```bash
curl -X POST -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/notes/{note_id}/confirm
```

### POST /api/notes/{note_id}/invalidate -- Protected

Mark a note as obsolete.

```bash
curl -X POST http://localhost:8080/api/notes/{note_id}/invalidate \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"reason": "Auth system was refactored to OAuth"}'
```

### POST /api/notes/{note_id}/supersede -- Protected

Replace a note with a new one (preserves history).

```bash
curl -X POST http://localhost:8080/api/notes/{note_id}/supersede \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "note_type": "guideline",
    "content": "Use OAuth tokens instead of JWT",
    "importance": "high"
  }'
```

### POST /api/notes/{note_id}/links -- Protected

Link a note to a code entity.

```bash
curl -X POST http://localhost:8080/api/notes/{note_id}/links \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{
    "entity_type": "function",
    "entity_id": "validate_user"
  }'
```

**Entity Types:** `file`, `function`, `struct`, `trait`, `module`, `task`, `plan`

### DELETE /api/notes/{note_id}/links/{entity_type}/{entity_id} -- Protected

Remove a link between a note and entity.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/notes/{note_id}/links/file/src%2Fauth.rs
```

### GET /api/entities/{entity_type}/{entity_id}/notes -- Protected

Get notes directly attached to an entity.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/entities/function/validate_token/notes
```

### GET /api/projects/{project_id}/notes -- Protected

List notes for a specific project.

```bash
curl -H "Authorization: Bearer <JWT>" \
  "http://localhost:8080/api/projects/{project_id}/notes?status=active"
```

---

## Personas -- Protected

Who an agent can be: what it knows first, and how it works.

### GET /api/personas

Of a project (`project_id`), or of all the projects of a workspace (`workspace_slug`): those that are of no project come with
these. One of the two is required.

| Parameter | |
|-----------|---|
| `status` | `active`, `emerging`, `dormant`, `archived` |
| `search` | In the name or in the description, whatever the case |
| `sort_by=status` | Those that serve first, the archived ones last; else, the most alive first |
| `with=knows` | Each says how much it knows: `"knows": {"files": 12, "first_files": ["src/api/routes.rs"], "skills": 1}` |
| `limit`, `offset` | |

### PUT /api/personas/{persona_id}

What is told changes, the rest stays. `complexity_default`, `timeout_secs`, `max_cost_usd`, `model_preference` and
`system_prompt_override` told `null` go back to what is usual.

### POST /api/personas/auto-build

One that begins with what a part of the code is: `{project_id, name, description?}` and at least one of `entry_function` (and
what it calls, `depth` calls away), `file_pattern` (`src/api/**`), `community_id` (files that the analysis of the code put
together, as `POST /api/personas/detect?project_id=` proposes them; `404` when the project has none of this number).

### GET /api/personas/{persona_id}/subgraph

All that it is linked to: `files`, `functions`, `notes`, `decisions`, `skills`, `protocols`, `parents`, `children`, each with
its `weight`. What an identifier does not name is told by its `name` (the first 300 characters of a note or of a decision) and
a `detail`: the type of a note, what a decision chose, the status of a skill.

---

## Protocols -- Protected

A protocol is a procedure: states, and what makes one go from one to the next. Each time that one goes through it is a run.

### GET /api/protocols -- Protected

Those of a project (`project_id`) or of all the projects of a workspace (`workspace_slug`), the last changed first. Those that
are of no project come with either. `400` when neither is told.

| Parameter | |
|---|---|
| `category` | `system` or `business` |
| `starts` | `itself`: only those that start without being asked to (`event`, `scheduled`, `auto`) |
| `search` | Words of the name or of the description |
| `with` | `holds`: each comes with `holds`, what it is made of (`states`, `transitions`, `sub_protocols`) and its `last_run` |
| `limit`, `offset` | A page |

`GET /api/protocols/{protocol_id}` answers one with all its `states` and all its `transitions`.

### GET /api/protocols/runs -- Protected

The runs of every protocol, the last started first, by `status`, `project_id` or `workspace_slug`; each with its `protocol_name`.
A run is of the project that it was started in; one that says none is of the project of its protocol.
`GET /api/protocols/runs/{run_id}/tree` answers one with those that it waits for, each named too.

### GET /api/event-triggers -- Protected

What makes a protocol start by itself. Those that can start something in a project (`project_id`) or in the projects of a
workspace (`workspace_slug`), those of every project with them; all of them when neither is told. Each comes with the
`protocol_name` of what it starts, absent when that protocol is gone.

A trigger answers to the events whose kind is its `entity_type_pattern` and whose action is its `action_pattern` (`null`:
whatever it is), and that say what its `payload_conditions` ask: a value for each name, or a list of which one is enough. With a
`project_scope`, only to what is of that project, whether the event says it or not. It then rests for `cooldown_secs`. It never
answers to the runs of the protocol that it starts. What `POST`, `PUT /{id}`, `DELETE /{id}`, `POST /{id}/enable` and
`/{id}/disable` change holds from the next event on.

### GET /api/runs -- Protected

The runs of every plan, the last started first; each with its `plan_title`, empty when that plan is gone.

| Parameter | |
|---|---|
| `workspace_slug` | Those of the plans of its projects |
| `status` | `running`, `completed`, `completed_with_errors`, `failed`, `cancelled`, `budget_exceeded`, `interrupted`; `400` for another |
| `search` | Words of the title of the plan, or of the branch |
| `limit`, `offset` | 50 when nothing is told, 200 at most |

## Sync & Watch

### POST /api/sync -- Protected

Manually sync a directory: that of a project, one inside it, or one of no project.

```bash
curl -X POST http://localhost:8080/api/sync \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"path": "/path/to/project", "project_id": "optional-uuid"}'
```

The answer is that of `POST /api/projects/{slug}/sync`. The files of the project that are outside of `path` stay as they
are, and a `path` that is not in the directory of the project is refused (400).

### GET /api/watch -- Protected

Get file watcher status.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/watch
```

### POST /api/watch -- Protected

Watch the code of a project (`project_id`), or a directory of no project (`path`). With both, `path` is a directory of
the project.

```bash
curl -X POST http://localhost:8080/api/watch \
  -H "Authorization: Bearer <JWT>" \
  -H "Content-Type: application/json" \
  -d '{"project_id": "uuid"}'
```

### DELETE /api/watch -- Protected

Stop watching: everything, or one project with `?project_id=uuid`.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/watch
```

---

## Webhooks & Internal

### POST /api/wake -- Protected

An agent says that its task is over (`/hooks/wake` is the same, under its historical path).

```bash
curl -X POST http://localhost:8080/api/wake \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "task_id": "uuid",
    "success": true,
    "summary": "Implemented authentication",
    "files_modified": ["src/auth.rs"]
  }'
```

The files are named from the directory of the project, or by their whole path. They are read again, for the project that they
are in, then linked to the task (`modifies_files`): one that the agent just made is linked too. The task is `completed`, or
`failed`; `/ws/events` says so (`task`, `status_changed`) with the `summary`, and the lifecycle hooks and triggers on a status
start as they do when a person ends it.

The answer is `{"acknowledged": true}`, with `unknown_files` when some of the names are of no file. An unknown task is a `404`.

### POST /hooks/events/{source}/{trigger_id} -- Public (HMAC-signed)

Receives a delivery from an external sender (GitHub or a generic source) for a
`webhook` trigger whose config declares that `source`. **Off by default**: the route
is mounted only when `ingress.enabled: true` (or `INGRESS_ENABLED=true`); otherwise it
answers 404 like any unknown path.

No JWT: the lock is the HMAC-SHA256 of the raw body, `sha256=<64 hex>` in
`X-Hub-Signature-256` (or the header named by `config.signature_header`), keyed with
the secret the trigger names by reference (`config.secret_ref: "vault:<name>"`,
granted to the provider scope `trigger:<trigger id>`). A trigger with a plain
`config.secret` and a `source` is refused at creation.

**Deployment condition.** Enable this route only behind a reverse proxy that enforces
a read timeout on request **headers** and **bodies** (plus, ideally, a per-IP rate
limit and a connection limit). The server sets no HTTP header-read timeout (true of
the whole server, not only this route), so without that proxy a slow-header client
(slowloris) can hold connections open; the route's own body timeout starts only after
the headers are received.

A trigger that declares a `source` is received **only** by this route:
`POST /api/webhooks/{id}` refuses it with 400 (it would otherwise run unsigned for any
JWT holder).

```bash
curl -X POST http://localhost:8080/hooks/events/github/$TRIGGER_ID \
  -H "X-Hub-Signature-256: sha256=$HMAC_HEX" \
  -H "X-GitHub-Delivery: $DELIVERY_ID" \
  --data-binary @payload.json
```

| Status | When |
|--------|------|
| 202 | Accepted and journaled (`{"status":"accepted","event_id":...}`) |
| 404 | Unknown trigger, other source, or route off |
| 429 / 503 | Global route rate (`ingress.global_rate_per_minute`, 600, checked before any graph read), per-trigger rate (60/min, spent only after a valid HMAC), or route concurrency, exceeded (`Retry-After`) |
| 401 | Signature header missing or malformed, or HMAC invalid |
| 403 | No usable secret (no reference, vault locked, no grant) — or trigger disabled |
| 408 / 413 | Body read timeout (10 s) / body over `max_body_bytes` (1 MiB) |
| 409 | Replay: the same signed body (or the same delivery id) was already accepted |

Every refusal has the same body, `{"status":"rejected"}`. Refusals before the HMAC is
verified write nothing to the database; replays and disabled-trigger deliveries are
journaled after it.

### POST /internal/events -- Protected

Tells whoever listens here an event of another process (deprecated: with `NATS_URL`, the processes tell one another).

```bash
curl -X POST http://localhost:8080/internal/events \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"entity_type": "note", "action": "created", "entity_id": "uuid", "payload": {}, "timestamp": "2026-12-25T00:00:00Z"}'
```

### POST /api/feedback -- Protected

What somebody thinks of a result, from -1 to 1.

```json
{"target_type": "task", "target_id": "uuid", "score": 1.0, "comment": "It works", "project_id": "uuid", "session_id": "uuid"}
```

`target_type` is `note`, `decision`, `plan`, `task`, `commit` or `reasoning_path`. A note or a decision moves with it: its energy
and its links grow, or it is scarred. What a task or a plan is worth is for a person to say: an agent is refused (`403`). An agent
signs what it says of the rest (`submitted_by`). A target that does not exist is a `404`.

### GET /api/feedback -- Protected

What was said since the server started, the last first. **Query:** `target_type`, `target_id`, `project_id`, `limit` (50), `offset`.

### GET /api/feedback/stats -- Protected

How many said so (`total_feedback_count`), their mean (`avg_score`), and the same for each target (`stats`), the last judged first.
**Query:** `target_type`, `target_id`, `project_id`.

### GET /api/retrieval-ledger -- Protected

What was looked for in what is known: how often, by whom, and whether an answer used it (`snapshot`, `derived`), with the last
events (`recent`: names and scores, never what a note says). **Query:** `limit` (20, at most 200), `session_id`. A ratio that cannot
be measured yet is `null`. It is kept in memory.

### GET /api/reactor/status -- Protected

How this server follows what happens: `running`, `events_received`, `events_matched`, `handlers_invoked`, `handler_errors`.

---

## Hooks of an Agent -- Protected

What the hooks of an agent that PO did not start can ask. The agents that PO starts ask nothing: they
are told from inside.

| Method | Path | Answers |
|--------|------|---------|
| GET | `/api/hooks/resolve-project?path=…` | The project whose directory holds this file: `project_id`, `slug`, `root_path`; 404 when none does |
| GET | `/api/hooks/session-context?project_id=…` | Its five strongest skills, the plan and the task that are under way, its ten most important notes |
| POST | `/api/hooks/activate` | What its skills know of a call that is about to be made: `project_id`, `tool_name`, `tool_input` |
| GET | `/api/hooks/health` | How many calls were made, and how well the skills are cached |

`activate` answers `context` (to be given to the agent, as data), the skill it comes from, a better
tool when there is one (`redirect_suggestion`), and what the graph knows of the file that is read or
written (`file_profile`). 204: nothing to say. 429: more than 500 calls in a minute from one address.

---

## What Can Be Relied On -- Protected

An observation is read in a source; a deduction is concluded from premises, which are observations or deductions. How one stands
is always computed: `valid`, `retracted`, or `to_revalidate` when something that it rests on is withdrawn or contested. An unknown
claim is a `404`, and a change without a `cause` a `400`.

| Route | What it does |
|-------|--------------|
| `GET /api/epistemic/{id}/standing` | `{"id", "standing"}` |
| `GET /api/epistemic/{id}/journal` | Every change, the oldest first: `{"id", "journal": [{"node", "change", "with", "cause", "at"}]}` |
| `POST /api/epistemic/{id}/retract` | Withdraws it: `{"cause"}`. The answer names what rests on it (`to_revalidate`) |
| `POST /api/epistemic/{id}/restore` | Brings it back: `{"cause"}` |
| `POST /api/epistemic/contradictions` | Two claims cannot both hold: `{"a", "b", "cause"}` |
| `POST /api/epistemic/contradictions/resolve` | Somebody settled it: `{"a", "b", "cause"}` |
| `POST /api/epistemic/deductions` | Concludes: `{"statement", "rule", "rule_version" (1), "premises": [ids]}`. An agent's conversation is kept with it |

---

## Episodes -- Protected

What a protocol run or a conversation left: what it was asked, what it went through, what came out of it.

### GET /api/episodes -- Protected

**Query:** `project_id`, `limit` (20, at most 100), `source`: `run` (when it is not said), `session` or `all`. The last that ended
first.

### POST /api/episodes/collect -- Protected

`{"run_id", "project_id"}`, or `{"session_id"}`: the episode that the conversation would leave if it closed now. Nothing is
written. `{"episode": null}` when there is none; a run or a conversation of another project is a `400`.

### POST /api/episodes/anonymize -- Protected

`{"run_id", "project_id"}`: the same without what names the project, its people and its machines. Identifiers, paths, addresses and
hashes are replaced in every text, and a text that holds a secret is left empty.

### POST /api/episodes/export-artifact -- Protected

`{"project_id", "max_episodes" (50, at most 200), "include_structure" (true)}`: the episodes of a project, so anonymized, and the
files that change together, named from the directory of the project.

---

## Reasoning -- Protected

### POST /api/reason -- Protected

What is known about a question, as a tree of what leads to what.

```json
{"request": "How to refactor auth?", "project_id": "uuid", "depth": 4, "max_nodes": 50, "include_actions": true}
```

`max_nodes` is at most 500. The answer has the `id` of the tree, its `roots`, `depth`, `confidence`, `node_count`, and what can be
done (`suggested_actions`, the surest first). It needs an embedding provider. The same question, asked as far, has the same tree
until it is rated or expires.

### POST /api/reason/{tree_id}/feedback -- Protected

What following it was worth.

```json
{"followed_nodes": ["uuid"], "outcome": "success", "task_id": "uuid", "run_id": "uuid"}
```

`success` and `partial` make the notes that were followed, and the links between them, grow; `failure` scars them, and counts one
more for the `task_id`. A `success` keeps the tree, for the episode of `run_id` when there is one. `applied` says whether anything
moved. What was followed is of one project, that of the tree.

---

## Trajectories & Neural Routing -- Protected

What the conversations did, step by step, and the router that learns from it.

| Route | What it does |
|-------|--------------|
| `GET /api/trajectories` | `session_id`, `min_reward`, `max_reward`, `min_steps`, `max_steps`, `limit` (50, at most 200), `offset` |
| `GET /api/trajectories/stats` | How many, and what they were worth |
| `GET /api/trajectories/{id}` | One, with its steps |
| `POST /api/trajectories/similar` | `{"embedding": [256 numbers], "top_k" (10, at most 100), "min_similarity" (0.7)}` |
| `GET /api/neural-routing/status` | `enabled`, `mode`, `policy_ready` (a trained model is there: without one, `full` does what `nn` does), `collecting`, `cpu_guard_paused`, `metrics` |
| `GET /api/neural-routing/config` | Everything that it follows |
| `PUT /api/neural-routing/config` | `enabled`, `mode`, `inference_timeout_ms`, `nn_fallback`, `collection_enabled`, `collection_buffer_size`, `nn_top_k`, `nn_min_similarity`, `nn_max_route_age_days`: what is not said does not change |
| `POST /api/neural-routing/enable`, `/disable` | The router, the conversations that ask it, and what is collected of them. On, each message is read once by the embedding provider: what is kept of the conversation carries it, and the tool groups that a conversation resembling it used are added to what the rules chose — never over them, and nothing is taken away |
| `PUT /api/neural-routing/mode` | `{"mode": "nn"}` or `{"mode": "full"}` |

What it is told lasts until the server stops: what it does when it starts is in `config.yaml` (`neural_routing`).

---

## Sharing -- Protected

What may leave a project. Nothing does as long as nobody said so: sharing is off, and `manual`, until it is told otherwise.

| Route | What it does |
|-------|--------------|
| `GET /api/projects/{slug}/sharing` | `{"enabled", "policy"}` |
| `POST /api/projects/{slug}/sharing/enable`, `/disable` | Turns it on or off, and answers the same |
| `GET /api/projects/{slug}/sharing/policy` | `enabled`, `mode`, `min_shareability_score`, `type_overrides`, `l3_scan_enabled` |
| `PUT /api/projects/{slug}/sharing/policy` | `{"enabled", "mode": "manual" \| "suggest" \| "auto", "min_shareability_score": 0.7, "type_overrides": {"gotcha": "never"}}`: what is not given stays, and `type_overrides` replaces every rule. Its keys are types of notes, its values `auto`, `never` or `review` |
| `PUT /api/notes/{note_id}/sharing/consent` | `{"consent": "explicit_allow" \| "explicit_deny" \| "not_set"}`: it wins over the policy |
| `GET /api/projects/{slug}/sharing/preview` | What is decided of each note, the newest first: `decision` is `allow`, `deny` (and why, in `reason`) or `review` |
| `GET /api/projects/{slug}/sharing/suggest` | The active notes that nobody spoke about and that reach the score, the best first |
| `GET /api/projects/{slug}/sharing/last-report` | `stats`: `consent_allowed`, `consent_denied`, `consent_pending`, and `denied_reasons` with the `count` of each `reason` |
| `POST /api/projects/{slug}/sharing/retract` | `{"note_id" \| "content_hash", "reason"}`: signs a tombstone, and denies the note |
| `GET /api/projects/{slug}/sharing/tombstones` | Those of what the project took back. `verified` says whether the signature holds |
| `GET /api/projects/{slug}/sharing/history` | What was taken back, the last first: `limit` (50, at most 200), `offset` |

`preview` and `suggest` answer every note, or a part with `limit` and `offset`. A note that is denied leaves in no exported or
published skill, and no other project reads it.

---

## RFCs -- Protected

A note that is discussed, in sections, and that says where it stands. Each goes through its life in a run of its own of the
`rfc-lifecycle` protocol of its project.

### GET, POST /api/rfcs -- Protected

The last first: `status` (where it stands), `importance`, `project_id` or `workspace_slug`, `search` (in its title, its sections
and its tags), `limit` (50, at most 200), `offset`. With `transitions=true`, each says what can come next, as one alone does.

A new one has a `title`, its `sections` (`title`, `content`), and may have an `importance`, `tags` and a `project_id`: without a
project it is discussed, but goes through no life.

### GET, PATCH, DELETE /api/rfcs/{rfc_id} -- Protected

`available_transitions` says what can come next: a `trigger`, and the `target_state` that it leads to. It is not there when its
life is over, or when it has none.

### POST /api/rfcs/{rfc_id}/transition -- Protected

`{"action": "propose"}`: one of these triggers. The answer is what the RFC became. `400`, with what it can do, when it cannot go
that way.

---

## Documents -- Protected

The files that somebody attaches to a project, a conversation, a task…

### POST /api/documents -- Protected

A multipart form: `file`, and what it goes with, `project_id`, `session_id`, or `entity_type` with `entity_id`. Its text is read,
cut in pieces, and kept with its bytes. A file that nobody reads (a `.zip`, a picture) is kept as it is, `"extracted": false`.
The vectors come after the answer.

**Response:** `201`, with `id`, `filename`, `format`, `mime_type`, `size_bytes`, `sha256`, `page_count`, `chunk_count`,
`extracted` and `warnings`.

| Refusal | When |
|---------|------|
| `404` | What it goes with is not there: nothing is kept |
| `413` | The file is too big |
| `422` | The file is broken, or there is none, or a field makes no sense |
| `501` | This build does not read this format; the file has no fault |

### GET /api/documents -- Protected

Those of all that is named (`project_id`, `workspace_slug`: those of its projects, `session_id`, `entity_type` with
`entity_id`), the last first: `limit` (50), `offset`. `search` keeps those that have it in their name.

### GET, DELETE /api/documents/{document_id} -- Protected

What is known of it. Deleted, it goes with its pieces, and with its bytes when no other document has them.

### GET /api/documents/{document_id}/chunks -- Protected

Its text in order: `text`, `start`, `end`, `ordinal`, and the `page` when there are some.

### GET /api/documents/{document_id}/raw -- Protected

Its bytes, as they were sent.

### GET /api/refs/search, /api/refs/kinds -- Protected

What the `#` of the composer proposes for `q`, among the `kinds` that the server knows (`project_id`, `workspace_slug`, `limit`).

### POST /api/figures -- Protected

The picture of a diagram that `text` describes, in the language of Mermaid: `{ svg, width, height }`, in the colours of the
screens. It holds no script, no link and nothing that is elsewhere. `400` says why a text is no diagram; 50 000 characters
and five seconds at most.

### POST /api/scenes/picture -- Protected

A 3D scene of a conversation as a person first sees it: `scene` is the body of an `iso-scene` block, `around` and `over` go
round it and over it (degrees), `moment` picks one of its frames. `{ png, width, height, names, unnamed, unseen }`: the
picture is a PNG in base64, where each name has a number (`names`, from 1); `unnamed` is how many have none, and `unseen` is
what is behind the others or too small. The code of a project is read as by `GET /api/projects/{slug}/code/map`. `400` says
all that is to be corrected in a scene that the screens would refuse. The agents see it with `chat(action: "look_at_scene")`.

---

## Meilisearch Maintenance

### GET /api/meilisearch/stats -- Protected

Get code index statistics.

```bash
curl -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/meilisearch/stats
```

### DELETE /api/meilisearch/orphans -- Protected

Delete documents without project_id.

```bash
curl -X DELETE -H "Authorization: Bearer <JWT>" \
  http://localhost:8080/api/meilisearch/orphans
```

---

## Error Responses

All errors follow this format:

```json
{
  "error": "Error message",
  "code": "ERROR_CODE",
  "details": {}
}
```

### Common Error Codes

| Code | HTTP Status | Description |
|------|-------------|-------------|
| `UNAUTHORIZED` | 401 | Missing or invalid JWT token |
| `FORBIDDEN` | 403 | Token valid but insufficient permissions |
| `NOT_FOUND` | 404 | Resource not found |
| `VALIDATION_ERROR` | 400 | Invalid request data |
| `CONFLICT` | 409 | Resource already exists |
| `INTERNAL_ERROR` | 500 | Server error |
| `storage_full` | 507 | Nothing was written: the disk of the base is full |
| `storage_stopped` | 503 | The base could not keep a write: PO has to be started again |
