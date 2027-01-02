# Chat & WebSocket Guide

Real-time chat with Claude and live CRUD notifications via WebSocket connections.

---

## Overview

What happens on the server is told as it happens, on four WebSockets:

| Socket | What it tells |
|--------|---------------|
| [`/ws/chat/{session_id}`](#chat-websocket-wschatsession_id) | One conversation, in both directions |
| [`/ws/events`](#crud-events-websocket-wsevents) | Every write (created, updated, deleted, linked, unlinked), what moves in the graph, and the conversations that one names |
| [`/ws/activity`](#activity-websocket-wsactivity) | The same as a journal: numbered, each event with its project, taken up again where one left it |
| [`/ws/run/{run_id}`](#plan-run-websocket-wsrunrun_id) | The execution of a plan, and what its agents say |

The chat system is built on the [nexus-claude SDK](https://github.com/anthropics/nexus-claude) with full memory support. Conversations are session-based and persisted in Neo4j, allowing resume and replay.

---

## Architecture

```
Client <--> WebSocket <--> ChatManager <--> nexus-claude SDK <--> Claude
                                |                    |
                           Neo4j (sessions,     NATS (cross-instance
                            messages, events)    chat relay, events)
```

- **ChatManager** manages active sessions, broadcast channels, and the nexus-claude SDK integration
- **Neo4j** persists session metadata, message history, and structured chat events for replay
- **Meilisearch** indexes messages for full-text search across sessions
- **NATS** enables cross-instance chat relay (RPC send, interrupt forwarding, streaming snapshots) and CRUD event sync
- **EventBus** broadcasts CRUD events to all connected `/ws/events` clients (local + NATS hybrid)

---

## Opening a Socket

The four of them open the same way.

1. **Who you are** is checked before the socket is open, by the session cookie, or by `?ticket=...` for a client whose upgrades
   carry no cookie: `POST /auth/ws-ticket` gives one, good once, for 30 seconds ([Authentication](authentication.md)). Without
   either, the answer to the upgrade is `401`. Nothing else is said before that, not even whether what you ask for exists.
2. **Send `ready`** (the text, or `"ready"`) once you listen. What you send before it is not read.
3. The server answers `auth_ok`, and starts to tell. All that happened since the upgrade is told.

```javascript
const { ticket } = await fetch("http://localhost:8080/auth/ws-ticket", {
  method: "POST",
  headers: { Authorization: `Bearer ${token}` },
}).then((r) => r.json());
const ws = new WebSocket(`ws://localhost:8080/ws/events?ticket=${ticket}`);
ws.onopen = () => ws.send("ready");
```

```json
{"type": "auth_ok", "user": {"id": "uuid", "email": "user@example.com", "name": "Alice"}, "features": ["refs_v1"]}
```

`features` names what this server can do more than the first ones; it is absent when there is nothing. A client that never says
`ready` is answered after 5 seconds.

**While it is open**, the server sends a ping every 30 seconds, which every WebSocket client answers by itself. One that answers
none for 60 seconds, or that stops reading, is cut.

**When it closes**, the code says why: `1000`, all was said (the execution is over); `1001`, the server closes, or gave up on a
client that does not answer. Anything else is a failure of the connection. Connect again in all cases but the first.

---

## Chat WebSocket (`/ws/chat/{session_id}`)

### Connection

Connect to an existing session by its UUID: `404` when there is none, `501` when the chat is not enabled on this server. A
session is created by `POST /api/chat/sessions` or by the `chat` MCP tool.

#### Query Parameters

| Parameter | Description |
|-----------|-------------|
| `last_event` | Last event sequence number seen by the client (for partial replay). Default: `0` |

```javascript
const ws = new WebSocket('ws://localhost:8080/ws/chat/SESSION_UUID?last_event=42');
```

### Connection Lifecycle

1. **`auth_ok`**, once you said `ready` ([Opening a Socket](#opening-a-socket))
2. **Replay** -- the persisted events since `last_event` (with `"replaying": true`)
3. **Streaming snapshot** -- when a turn is under way, what it has done so far, and its partial text
4. **`pending_queue`** -- the messages that wait
5. **`replay_complete`** -- the replay is finished
6. **Live events** -- all that the conversation says, whichever program runs it: one that stops is `session_dormant`, and the
   next message starts another
7. **`streaming_status`** comes again every 30 seconds while a turn runs, so that a long silence is not taken for a dead socket

### Sending Messages (Client to Server)

All client messages are JSON with a `type` field. They are done in order, while the conversation goes on being told: a message
that starts an engine again can take a minute. All that was sent is done, even when the client leaves. 64 can wait; one more is
refused with an `error`.

#### `user_message` -- Send a chat message

```json
{"type": "user_message", "content": "Search for authentication code"}
```

If the session is not currently active (no CLI process running), the server automatically resumes it.

#### `interrupt` -- Interrupt the current operation

```json
{"type": "interrupt"}
```

A delivered interrupt is followed by a watchdog. If the turn is still streaming
5 s later (its task never read the cancellation: a store call that never
answered, for instance), the server abandons the turn itself: the task is
aborted, `streaming_status` goes to `false` and an `error` event with
`code: "turn_abandoned"` says why. Messages held during the turn stay queued
and go out after the next one. Events the turn had already handed to the
store are still written; if it was stopped before its answer was complete,
part of that answer may be missing after a reload.

Each post-stream step (memory, auto-continue, objective reminder) runs under
a 30 s budget, and so does the wait for the turn's own events to be saved. A
step that overruns is skipped: `error` with `code: "post_stream_step_abandoned"`,
`reason` naming the step. A save that overruns is not dropped: it keeps running
and lands when the database answers, the turn goes on (queued messages are
sent), and `error` with `code: "persistence_delayed"` (`reason`: the step, e.g.
`persist_events`) tells the client that a reload may not show the latest
messages yet. Both are also logged by the server with the step name.

#### `permission_response` -- Respond to a permission request

```json
{"type": "permission_response", "id": "pr_1", "allow": true, "scope": "session"}
```

`scope` (optional, default `once`) says how long an approval lasts: `once` (this call) or
`session`. Both engines declare what they accept in `system_init.capabilities.permission_scopes`
(the Claude Code engine: `["once", "session"]`, in the whole Claude Code capability object, as
the agent engine stamps it); a scope not declared is refused. A `session`
approval is decided by the BACKEND (`chat::session_grants`), never handed to the provider as a
rule (no nexus `allow` entry, no `updatedPermissions` to the CLI): the provider is answered
`once`, and the backend answers itself the later requests of the SAME session that the grant
covers. A grant only ever covers exactly what the user saw and approved, and only for an action
that cannot run code the model can change. Everything is an allowlist; anything else is refused
(`permission_scope_unsupported`, the user answers `once`):

- **the request must carry the whole call.** The Claude Code engine and the native engine hand
  the model's own tool input. On Codex, only an MCP tool call whose elicitation carries its
  arguments (`tool_params`) qualifies. Never Codex's `apply_patch` (its input is `{reason}`: no
  path, no diff, so one grant would cover every later patch), its `shell` (nexus joins the argv
  with spaces: `["rm","a b"]` and `["rm","a","b"]` read the same) or `request_permissions`;
  never an ACP agent;
- **the identical call** (same tool, same input; a command's surrounding blanks trimmed, its
  `description` ignored, every other field compared) for: the read-only built-in tools of the
  native engine (`mcp__nexus__Read`, `Glob`, `Grep`, `LS`, `NotebookRead`, identified by the
  adapter, never by the name's suffix; never the whole tool, which would cover any later read
  the session can reach), the file tools (`Write`, `Edit`,
  `MultiEdit`, `NotebookEdit`), a read of the Claude Code CLI (it asks a read only outside the
  working directory, so never the whole tool), `WebFetch`, `WebSearch`;
- **a third party's MCP tool, only when the operator declared it read-only**, by its exact name,
  in `CHAT_READ_ONLY_MCP_TOOLS` (comma separated `mcp__<server>__<tool>`; no pattern, no server
  alone, never a `nexus` tool; empty by default): then the identical call. A tool's name says
  nothing of what it does, and the MCP `readOnlyHint` annotation does not reach the backend, so
  an undeclared one (`mcp__acme__Read` included) is allowed `once` only, on every engine. A
  declared tool named like a command tool also goes through the command checks below. **Limit:
  a declaration binds a NAME, not a server.** The Claude Code CLI also loads the project's
  `.mcp.json`, and a project server may take the name of a server configured elsewhere; a
  configuration the model can edit could then put another program behind a declared name (the
  CLI still asks to approve a new project server, and a new session is needed). So at every
  opening (new session, resume) the backend ignores, for that session, a declaration whose
  server a `.mcp.json` of the project (its directory or one above) defines, and every
  declaration when such a file cannot be read for sure or the session is remote. Declare only
  tools of servers the projects cannot redefine: the backend's own servers, or servers whose
  name no project's `.mcp.json` uses (projects whose MCP configuration is not reviewed should
  not have their servers approved for all). The backend does not pass a strict MCP
  configuration to the CLI: it would drop every server configured outside the backend (user and
  project scopes), i.e. the very servers one would declare, and the users' own tools with them;
- **the identical command line** (`Bash`, `Monitor`, or a declared tool named like one) only
  when every simple command of it (split on `; & | ( )` and new lines) runs one of these
  programs, plainly named: `ls`, `cat`, `head`, `tail`, `wc`, `grep`, `egrep`, `fgrep`, `rg`
  (without `--pre`, `--pre-glob`, `--hostname-bin`), `find` (without `-exec`, `-execdir`, `-ok`,
  `-okdir`, `-delete`, `-fprint`, `-fprint0`, `-fprintf`, `-fls`), `fd` / `fdfind` (without
  `-x`, `-X`, `--exec`, `--exec-batch`), `sort` (without `--compress-program`, `-o`,
  `--output`), `uniq` (one operand at most: its second is a file it writes), `cut`, `tr`, `nl`,
  `diff`, `cmp`, `stat`, `file` (without `-C`, `--compile`), `du`, `df`, `tree` (without `-o`,
  `-R`), `pwd`, `echo`, `printf` (without `-v`), `which`, `basename`, `dirname`, `realpath`,
  `readlink`, `whoami`, `uname`, `id`, `true`, `false`. A forbidden option is refused
  abbreviated too (`--compress`), with its value attached or after `=`, and inside a cluster of
  short options; an unquoted glob is refused next to a program that has one (a file named like
  the option). What the line writes is therefore only what its own redirections write. Everything
  else is refused: interpreters, shells, scripts given by path, task runners and build tools,
  tools that load project files (`eslint`, `vite`, `mypy`...), `git` (hooks, `core.fsmonitor`,
  diff drivers), `sed`, `awk`, `jq`, `tar`, `sqlite3`, `xargs`, `env`, `tee`, `sudo`, any builtin
  that changes how a name resolves (`export`, `hash`, `enable`, `alias`, `cd`...), an assignment
  in front (`PATH=./bin ls`);
- **a line that cannot be read for sure** gets no grant: an expansion (`$` outside single quotes,
  a backquote, `<(...)`), a brace outside quotes (`{bash,x.sh}` runs `bash x.sh`), a backslash
  outside single quotes (`ba\⏎sh x.sh` is a line continuation), an unquoted `^`, `~` or `#`
  (zsh's extended glob operators; a `~` home and a `#` comment go with them), an unterminated
  quote, a control character;
- **never** `SlashCommand`, `Skill` (they run a file the model can edit), `Task` / `Agent`,
  `TaskStop`, or a tool the backend does not know.

The working directory is **not** part of the match: both engines keep the `cd` of one call for
the next, so a grant of `ls` lists whatever directory the shell is in, and a grant of
`echo x > out` writes `out` there. The programs are found through the server's `PATH` (neither
engine keeps an environment change from one call to the next).

Only requests the provider asked reach the backend, after its own policy (read-only access,
denies, trust) and the project's consent. Another session, or the same one after a restart, asks
again.

**`always` (P11b)** is kept by the backend too, never by a provider: nexus's `allow` list and
the Claude Code CLI's settings (`localSettings`, `updatedPermissions`) never receive a lasting
rule, and none of the CLI's `permission_suggestions` (`setMode`, `addDirectories`, a
whole-program rule) is ever applied. The CLI's `.claude/settings.local.json` lives in the
project, where a model allowed to edit files could grant itself rules: the backend neither
writes nor reads it. What `always` covers is decided by the same comparator, stricter
(`session_grants::lasting_grant_for`): the **identical** call only (never a prefix), no file
tool (`Write`, `Edit`, `MultiEdit`, `NotebookEdit`), and for a command ONE simple command of the
allowlist above with no operator (`;`, `&`, `|`, `(`, `)`, a new line), no redirection and no
glob outside quotes; never a call asking `dangerouslyDisableSandbox`, never one holding a bidi
or invisible format character; only on the Claude Code CLI and the native engine. A rule belongs
to a **person and a project's root directory** (the session's owner, its project slug, and the
canonical root the slug names, symbolic links resolved): `always` is offered
(`capabilities.permission_scopes` of `system_init`) only to a session that has an owner and a
project, runs IN that root (its canonical working directory equals the project's canonical root;
a subdirectory, a sibling or a link out of it gets no lasting rule), and when the server keeps
lasting rules (`CHAT_PERMISSION_RULES_DIR`, default `<config>/project-orchestrator/permission-rules`,
unix only). The rule is written after the provider took the answer, in a `0700` directory, one
file per person (written to a fresh `O_EXCL` temporary file renamed over it, under an
inter-process lock); a file or a directory another user could write, or a symbolic link, is
ignored, and every stored rule goes through the comparator again (a rule edited by hand into
`Bash(*)` holds nothing). The backend answers the later requests a rule covers, in any session
of that person running in that project's root on this machine, with
`permission_decision {scope: "always", rule}` (the rule reads with every compared field:
`Bash: ls [timeout=5000]`). Both engines keep the `cd` of one command for the next: once a
command that is not one plain read-only command ran in a session (a `cd`, a chain, a script),
no lasting rule covers a COMMAND in that session any more (the shell's directory cannot be
checked), it is asked. Each `permission_request` carries `"always": true` when that very call
may be approved for good (absent: `always` would be refused). Only a person signed in with
their own session token answers `always`: an MCP token, an agent's, the server's account or the
anonymous user get 403 on REST and an `error` frame `{"code": "permission_forbidden", "reason":
"not_a_person"}` on the WebSocket (`once` and `session` unchanged); a rule
that cannot be written leaves the call granted for the session and the decision says
`session`. The rules are read at each request: `GET /api/chat/permission-rules[?project=<slug>]`
lists the caller's rules and `DELETE /api/chat/permission-rules/{id}` revokes one, effective at
the next request (human routes: an agent's or an MCP token gets 403). Rules live on the
machine of the instance that owns the session.

A scope that
cannot be kept is refused with an `error` frame `{"code": "permission_scope_unsupported",
"reason": "<scope>", "request_id": "<id>"}` (`request_id`: the `id` of the refused answer, so a
client with several requests waiting marks the right one); nothing is answered and the request
stays waiting. An answer to a request
that no longer waits (answered by the backend under a grant, or from another tab) is ignored,
on the WebSocket as on REST and NATS. When the program that asked has stopped, the `error` has `code: "permission_gone"`: go on
with a message. When the answer could not be delivered it is `permission_undelivered`, and the request can be answered again. The resulting `permission_decision` carries `scope` and
`rule` (what a session grant covers, e.g. `Bash: ls -la`). The REST twin
`POST /api/chat/sessions/{id}/permissions/{request_id}` takes `{"allow", "scope"?}` (400
`permission_scope_unsupported`); it is a human route (an agent session token gets 403). Only
the person the conversation belongs to answers it (the one who opened it, or the person behind
the agent session that opened it, or the person whose MCP token opened it; a session the server
opened itself has no owner): another person gets 403 on REST and, on the WebSocket, an `error`
frame `{"code": "permission_forbidden", "reason": "not_owner", "request_id": "<id>"}`; nothing
is answered. The check fails closed: when the session cannot be read, the WebSocket refuses with
`"reason": "owner_unreadable"` (REST: 500 / 404), and with the authentication off (no person
behind the caller) a session that has an owner is refused on both.

#### `input_response` -- Respond to an input request

```json
{"type": "input_response", "id": "ir_1", "content": "option B"}
```

#### `set_auto_continue` -- accepted and ignored (compatibility)

```json
{"type": "set_auto_continue", "enabled": false}
```

Auto-continue is **always on**, with a cap (PO decision 7b95342a, 12/10/2026): when a turn
stops on its `max_turns` limit (`error_max_turns`), the backend announces `auto_continue`
(`session_id`, `delay_ms`) and sends a "Continue" hint after the delay, on both engines. At most
5 continuations in a row (`post_stream::MAX_AUTO_CONTINUES`, for interactive and runner sessions
alike); past the cap the turn stays stopped, and the next chain starts from the next turn
somebody asks for (a turn that ends within its limit also ends the chain). A Stop during the
delay cancels the continuation.

There is no per-session toggle any more. `set_auto_continue` is still accepted, for older
frontends, but ignored (logged at debug, also when relayed over NATS): the socket answers
with `auto_continue_state_changed` carrying the session's **real** state, so an old toggle
snaps back to it. The same frame (`session_id`, `enabled`, `seq: 0`) is still sent once after
`replay_complete` on connect; the current frontend reads neither. `enabled` is `true` unless
the operator turned auto-continue off with `CHAT_AUTO_CONTINUE=false` (runner sessions always
continue). The `auto_continue` flag older versions persisted on `ChatSession` nodes is no
longer read.

### Server Event Types (12 types)

Events sent from the server to the client. Each event includes a `type` field and optionally a `seq` (sequence number) for replay ordering.

| Event | Description | Payload Fields |
|-------|-------------|----------------|
| `user_message` | Echo of the sent message (for multi-tab sync) | `content` |
| `assistant_text` | Text response chunk from Claude | `content` |
| `thinking` | Claude's extended thinking content | `content` |
| `tool_use` | Claude is invoking a tool | `id`, `tool`, `input` |
| `tool_result` | Result of a tool invocation | `id`, `result`, `is_error` |
| `tool_timing` | When a tool call really ran, as the engine saw it; stored and sent right after its `tool_result` (or `tool_cancelled`). Times in seconds, milliseconds as the fraction. The wait for the user is `permission_requested_at`..`permission_resolved_at` (`permission_outcome`: `allowed` / `denied`); the run is `run_started_at`..`ended_at`, and `run_started_at` is absent rather than estimated (denied, never answered, a question, an engine without host hooks). `cancelled`: ended by a cancellation; `incomplete`: a permission request named no call | `id`, `ended_at`, optional `called_at`, `started_at`, `permission_requested_at`, `permission_resolved_at`, `permission_outcome`, `run_started_at`, `cancelled`, `incomplete`, `parent_tool_use_id` |
| `tool_use_input_resolved` | Full input resolved for a tool_use (emitted when the complete input arrives after an initial empty one) | `id`, `input` |
| `permission_request` | Claude needs permission to use a tool | `id`, `tool`, `input` |
| `ask_user_question` | Claude asks the user a question (AskUserQuestion tool) | `id`, `tool_call_id`, `questions`, `input` |
| `result` | Conversation turn completed | `session_id`, `duration_ms`, `cost_usd` (optional) |
| `stream_delta` | Raw streaming text token (real-time) | `text` |
| `streaming_status` | Stream state change | `is_streaming` (boolean) |
| `error` | An error occurred | `message`, `code` (optional, e.g. `turn_abandoned`, `persistence_delayed`, `post_stream_step_abandoned`, `refs_invalid`), `reason` (optional) |

#### Special Control Events

These events are not `ChatEvent` variants but are sent by the WebSocket handler for connection management:

| Event | Description |
|-------|-------------|
| `auth_ok` | The socket is open, and who you are |
| `replay_complete` | All persisted events have been replayed |
| `partial_text` | Accumulated stream_delta text snapshot (mid-stream join) |
| `events_lagged` | Client fell behind the broadcast; some events were skipped |
| `session_dormant` | Its program has stopped (idle timeout). The next message starts another |

#### Example Event

```json
{
  "type": "tool_use",
  "id": "tu_abc123",
  "tool": "search_code",
  "input": {"query": "authenticate", "project_slug": "my-api"},
  "seq": 15,
  "created_at": 1760099999.123
}
```

`created_at` is a server time in seconds since the epoch, with the milliseconds as the fraction (the
unit of `created_at` in `GET /api/chat/sessions/{id}/messages`). A replayed event carries the time it
was stored; a live event (local or relayed over NATS) the time the server forwards it. Events of the
mid-stream snapshot sent on join carry none.

#### Replay Events

During the replay phase, events include `"replaying": true` so the client can distinguish replayed history from live events:

```json
{
  "type": "assistant_text",
  "content": "I found the authentication module.",
  "seq": 3,
  "replaying": true,
  "created_at": 1760099990.457
}
```

---

## CRUD Events WebSocket (`/ws/events`)

Real-time notifications for all CRUD operations across the system. Useful for building live dashboards and keeping UIs in sync.

### Query Parameters (Filtering)

| Parameter | Description | Example |
|-----------|-------------|---------|
| `entity_types` | Entity types, separated by commas. One that does not exist is a `400` | `task,plan,note` |
| `project_id` | Filter events by project UUID | `550e8400-...` |
| `layers` | Layers of the graph, separated by commas (`code`, `knowledge`, `fabric`, `neural`, `skills`, `behavioral`, `pm`) | `knowledge,neural` |
| `sessions` | Conversations to follow too, 64 at most (`400` beyond) | `uuid-a,uuid-b` |

```javascript
const ws = new WebSocket('ws://localhost:8080/ws/events?entity_types=task,plan&project_id=UUID');
```

Events without a `project_id` (global events) always pass through the project filter.

### Entity Types (15)

| Entity Type | Serialized Name |
|-------------|-----------------|
| Project | `project` |
| Plan | `plan` |
| Task | `task` |
| Step | `step` |
| Decision | `decision` |
| Constraint | `constraint` |
| Commit | `commit` |
| Release | `release` |
| Milestone | `milestone` |
| Workspace | `workspace` |
| WorkspaceMilestone | `workspace_milestone` |
| Resource | `resource` |
| Component | `component` |
| Note | `note` |
| ChatSession | `chat_session` |

### Actions

| Action | Description |
|--------|-------------|
| `created` | A new entity was created |
| `updated` | An existing entity was modified |
| `deleted` | An entity was removed |
| `linked` | A relationship was created between two entities |
| `unlinked` | A relationship was removed between two entities |

### Event Format

```json
{
  "entity_type": "task",
  "action": "updated",
  "entity_id": "550e8400-e29b-41d4-a716-446655440000",
  "related": {
    "entity_type": "release",
    "entity_id": "660e8400-e29b-41d4-a716-446655440001"
  },
  "payload": {"status": "completed"},
  "project_id": "770e8400-e29b-41d4-a716-446655440002",
  "timestamp": "2026-02-10T14:30:00.000Z"
}
```

Notes:
- `related` is only present for `linked`/`unlinked` actions
- `payload` is omitted when null (e.g., for `deleted` events)
- `project_id` is omitted for global events (workspace-level operations)

### Graph Moves

What moves in the graph comes by groups, of ten or of what a tenth of a second brought. `kind` tells the frames of this socket
apart: a write has none.

```json
{"kind": "graph_batch", "count": 2, "events": [{"kind": "graph", "type": "node_created", "layer": "knowledge", "node_id": "..."}]}
```

### Conversations

Each event of the conversations named in `sessions` comes at once, as `/ws/chat` gives it. A conversation is followed before it
starts and after it stops.

```json
{"kind": "chat", "session_id": "uuid-a", "event": {"type": "tool_use", "id": "tu_1", "tool": "Read", "input": {}}}
```

### Missed Writes

A client that is slower than what happens (1,024 writes behind) is not told all of it. It is told that: what it shows is to be
read again. The writes that come next are told as usual.

```json
{"kind": "missed", "count": 212}
```

---

## Activity WebSocket (`/ws/activity`)

What happens, as a journal. Read what runs now first (`GET /api/activity/snapshot`), and connect with its `last_event_seq`.

| Parameter | Description |
|-----------|-------------|
| `project_id`, or `workspace_slug` | Of one project, or of those of a workspace (`404` when there is none). An event whose project is not known is not told |
| `entity_types` | `plan_run`, `protocol_run`, `chat_session`, `entity`, `system`, separated by commas |
| `statuses` | States, separated by commas. An event that says none is always told |
| `last_seq` | The last number that you saw: what you missed comes again, out of the last 1000 events |

```json
{"kind": "ready", "seq": 4182, "replayed": 3}
{"kind": "activity", "event": {"seq": 4180, "ts": "...", "category": "plan_run", "entity_id": "...", "project_id": "...", "status": "running"}}
{"kind": "lag_dropped", "skipped": 12}
```

`lag_dropped` says that there is a hole: read what runs now again. `skipped` is `0` when nobody knows how many are missing: the
server was started again since your `last_seq`, and the journal is told from its beginning.

---

## Plan Run WebSocket (`/ws/run/{run_id}`)

An execution, until its end. `404` when it does not exist.

| Frame | When |
|-------|------|
| `{"type": "run_status", "running", "tasks_completed", "tasks_total", "active_sessions": [{"task_id", "task_title", "session_id"}]}` | First, and at the end |
| `{"type": "runner_event", "event"}` | The execution tells: a wave, a task, a cost, its end |
| `{"type": "chat_event", "task_id", "session_id", "event"}` | An agent says something, in the conversation of its task |

The socket closes with the execution (`1000`). One that was over already says so, and closes.

---

## Chat Sessions

### REST Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/chat/sessions` | Create a new session and send the first message |
| GET | `/api/chat/sessions` | List sessions (optional `?project_slug=...` filter) |
| GET | `/api/chat/sessions/{id}` | Get session details |
| DELETE | `/api/chat/sessions/{id}` | Delete a session (closes active CLI process) |
| GET | `/api/chat/sessions/{id}/messages` | Get message history (paginated) |
| GET | `/api/chat/search?q=...` | Search messages across all sessions |
| POST | `/api/chat/sessions/backfill-previews` | Backfill title/preview for existing sessions |

#### Create Session Request

```bash
curl -X POST http://localhost:8080/api/chat/sessions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer eyJhbG..." \
  -d '{
    "message": "Help me refactor the auth module",
    "cwd": "/path/to/project",
    "project_slug": "my-project",
    "model": "claude-opus-4-6"
  }'
```

#### List Messages

```bash
curl "http://localhost:8080/api/chat/sessions/SESSION_UUID/messages?limit=50&offset=0" \
  -H "Authorization: Bearer eyJhbG..."
```

#### Search Messages

```bash
curl "http://localhost:8080/api/chat/search?q=authentication&project_slug=my-api&limit=10" \
  -H "Authorization: Bearer eyJhbG..."
```

### Session Lifecycle

1. **Create** -- `POST /api/chat/sessions` creates a new session in Neo4j and starts a Claude CLI subprocess
2. **Connect** -- Client connects to `/ws/chat/{session_id}` for real-time streaming
3. **Chat** -- Send messages via WebSocket, receive streaming events
4. **Idle timeout** -- After `session_timeout_secs` (default: 1800 = 30 minutes) of inactivity, the CLI subprocess is freed
5. **Resume** -- Sending a message to an inactive session automatically resumes the CLI process
6. **Delete** -- `DELETE /api/chat/sessions/{id}` closes the subprocess and removes the session from Neo4j

### Session Data Model

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "cli_session_id": "cli-abc123",
  "project_slug": "my-project",
  "cwd": "/path/to/project",
  "title": "Refactoring auth module",
  "model": "claude-opus-4-6",
  "created_at": "2026-02-10T10:00:00Z",
  "updated_at": "2026-02-10T10:15:00Z",
  "message_count": 12,
  "total_cost_usd": 0.45,
  "conversation_id": "conv-xyz-789",
  "preview": "Help me refactor the auth module"
}
```

---

## MCP Chat Tools (5)

These tools are available via the MCP protocol for programmatic access:

| Tool | Description |
|------|-------------|
| `list_chat_sessions` | List sessions with optional project filter and pagination |
| `get_chat_session` | Get session details by ID |
| `delete_chat_session` | Delete a session |
| `list_chat_messages` | List message history for a session (chronological order) |
| `chat_send_message` | Send a message and wait for the complete response (non-streaming, blocks until Claude finishes) |

### `chat_send_message`

This tool is designed for MCP clients that cannot handle streaming. It sends a message and waits for the complete response:

```json
{
  "message": "Search for authentication code",
  "cwd": "/path/to/project",
  "project_slug": "my-project",
  "session_id": "optional-existing-session-uuid",
  "model": "claude-opus-4-6"
}
```

---

## Configuration

The chat system is configured via environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `CHAT_DEFAULT_MODEL` | Default Claude model | `claude-opus-4-6` |
| `CHAT_MAX_SESSIONS` | Maximum concurrent active sessions | `10` |
| `CHAT_SESSION_TIMEOUT_SECS` | Idle timeout before subprocess is freed | `1800` (30 min) |
| `CHAT_MAX_TURNS` | Maximum agentic turns (tool calls) per message | `50` |
| `CHAT_AUTO_CONTINUE` | Operator kill switch of auto-continue: `false` or `0` stops interactive sessions from continuing a turn that stopped on its `max_turns` limit (runner sessions always continue). Any other value, or unset: on, capped at 5 continuations in a row | on |
| `PROMPT_BUILDER_MODEL` | Model for oneshot prompt builder (context refinement) | `claude-opus-4-6` |
| `MCP_SERVER_PATH` | Path to the MCP server binary | Auto-detected |

The chat system also inherits Neo4j and Meilisearch connection settings from the main configuration (`NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `MEILISEARCH_URL`, `MEILISEARCH_KEY`).

### NATS Configuration (Multi-Instance)

When NATS is configured, the chat system supports cross-instance routing:

| Variable | Description | Default |
|----------|-------------|---------|
| `NATS_URL` | NATS server URL (e.g., `nats://localhost:4222`) | _(none)_ |

With NATS enabled:
- **Chat messages** are routed to the instance hosting the active CLI session via request/reply RPC
- **Interrupt signals** are forwarded across instances
- **Streaming snapshots** are shared for mid-stream joins from other instances
- **CRUD events** are published to NATS and broadcast locally via HybridEmitter (with deduplication)

Without NATS, the orchestrator operates in single-instance mode with local broadcasting only.

---

## Troubleshooting

### WebSocket won't connect

- **`401`**: neither a cookie nor a ticket opens it. A ticket is good once, for 30 seconds: ask for another at each connection.
- **`403`**: the address of the account is not let in (`allowed_email_domain`).
- **Nothing comes**: send `ready` once the socket is open.

### Session not found (404)

The session must exist in Neo4j before connecting to the WebSocket. Create it first via `POST /api/chat/sessions` or the `chat_send_message` MCP tool.

### Session expired / inactive

When a session's CLI subprocess times out, it is freed but the session data remains. Sending a new `user_message` via WebSocket automatically resumes the session. No action needed.

### No events on `/ws/events`

- Verify that you said `ready`, and received `auth_ok`.
- Check your `entity_types` filter -- if specified, only matching events are forwarded.
- Ensure mutations are happening through the API/MCP layer (direct Neo4j changes are not detected).

### Events lagged

If the client is too slow to consume events, the broadcast channel drops older events. The server sends `{"type": "events_lagged", "skipped": N}`. The client may want to do a full state refresh from the REST API.

### The chat is not enabled on this server

If a route answers `501` with "the chat is not enabled on this server", the server was started without the required chat configuration (missing `MCP_SERVER_PATH` or nexus-claude SDK not available). What it keeps of the sessions can still be read.

---

## JavaScript Client Example

```javascript
class ChatClient {
  constructor(baseUrl, token) {
    this.baseUrl = baseUrl;
    this.token = token;
  }

  async connect(sessionId, onEvent) {
    // Good once: another one at each connection.
    const { ticket } = await fetch(`${this.baseUrl}/auth/ws-ticket`, {
      method: "POST",
      headers: { Authorization: `Bearer ${this.token}` },
    }).then((r) => r.json());
    const at = this.baseUrl.replace(/^http/, "ws");
    const ws = new WebSocket(`${at}/ws/chat/${sessionId}?ticket=${ticket}`);

    // The server tells nothing before.
    ws.onopen = () => ws.send("ready");

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);

      switch (data.type) {
        case "auth_ok":
          console.log("Authenticated as", data.user.email);
          break;
        case "replay_complete":
          console.log("Replay finished, ready for live events");
          break;
        case "assistant_text":
          onEvent("text", data.content);
          break;
        case "tool_use":
          onEvent("tool", { id: data.id, tool: data.tool, input: data.input });
          break;
        case "tool_result":
          onEvent("tool_result", { id: data.id, result: data.result });
          break;
        case "result":
          onEvent("done", { duration: data.duration_ms, cost: data.cost_usd });
          break;
        case "error":
          onEvent("error", data.message);
          break;
      }
    };

    return {
      send: (content) => ws.send(JSON.stringify({ type: "user_message", content })),
      interrupt: () => ws.send(JSON.stringify({ type: "interrupt" })),
      close: () => ws.close(),
    };
  }
}
```

---

## API Reference

See [MCP Tools Reference](../api/mcp-tools.md) for complete MCP tool documentation.

See [API Reference](../api/reference.md) for complete REST endpoint documentation.
