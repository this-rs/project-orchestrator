# CLAUDE.md

This file provides guidance to Claude Code when working on the project-orchestrator skill.

## Documentation

For user-facing documentation, see the `docs/` folder:

- **[Installation Guide](docs/setup/installation.md)** — Full setup instructions
- **[Getting Started](docs/guides/getting-started.md)** — Tutorial for new users
- **[API Reference](docs/api/reference.md)** — REST API documentation
- **[MCP Tools](docs/api/mcp-tools.md)** — All 22 MCP mega-tools documented
- **Integration Guides:**
  - [Claude Code](docs/integrations/claude-code.md)
  - [OpenAI Agents](docs/integrations/openai.md)
  - [Cursor](docs/integrations/cursor.md)
- **[Multi-Agent Workflows](docs/guides/multi-agent-workflow.md)** — Advanced coordination
- **[Knowledge Notes](docs/guides/knowledge-notes.md)** — Contextual knowledge capture system
- **[Workspaces](docs/guides/workspaces.md)** — Multi-project workspace coordination
- **[Authentication](docs/guides/authentication.md)** — JWT + Google OAuth setup
- **[Chat & WebSocket](docs/guides/chat-websocket.md)** — Real-time chat and events

## Project Overview

**Project Orchestrator** is a Rust-based service that coordinates AI coding agents on complex projects. It provides:

- Neo4j graph database for code structure and relationships
- Meilisearch for semantic search across code and decisions
- Tree-sitter for multi-language code parsing
- HTTP API for plans, tasks, decisions, and code exploration
- MCP server for Claude Code integration (22 mega-tools)
- File watcher for auto-syncing changes
- Authentication system: Google OAuth2, generic OIDC, password login + JWT, deny-by-default middleware
- Chat WebSocket for real-time conversational AI (migrated from SSE)
- Event system: live CRUD notifications via WebSocket
- YAML configuration system with env var overrides (priority: env > yaml > default)

## Build Commands

```bash
cargo build --release          # Build release binary
cargo test                     # Run all tests (1992 total, mock backends)
cargo clippy                   # Lint
cargo fmt                      # Format
```

## Running the Server

```bash
# Start backends first
docker compose up -d neo4j meilisearch

# Run server
./target/release/orchestrator serve --port 8080

# Or with debug logging
RUST_LOG=debug ./target/release/orchestrator serve
```

## MCP Server (Claude Code Integration)

The project-orchestrator can run as an MCP (Model Context Protocol) server, exposing all orchestrator functionality as tools for Claude Code.

### Building the MCP Server

```bash
cargo build --release --bin mcp_server
```

The binary will be at `./target/release/mcp_server`.

### Configuring Claude Code

Add to your Claude Code MCP settings (`~/.claude/mcp.json`):

```json
{
  "mcpServers": {
    "project-orchestrator": {
      "command": "/path/to/mcp_server",
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "your-password",
        "MEILISEARCH_URL": "http://localhost:7700",
        "MEILISEARCH_KEY": "your-meilisearch-key"
      }
    }
  }
}
```

Or use command-line arguments:

```json
{
  "mcpServers": {
    "project-orchestrator": {
      "command": "/path/to/mcp_server",
      "args": [
        "--neo4j-uri", "bolt://localhost:7687",
        "--neo4j-user", "neo4j",
        "--neo4j-password", "your-password",
        "--meilisearch-url", "http://localhost:7700",
        "--meilisearch-key", "your-key"
      ]
    }
  }
}
```

### Available MCP Mega-Tools

The MCP server exposes **22 mega-tools**, each with an `action` parameter to select the operation:

| Mega-Tool | Actions | Description |
|-----------|---------|-------------|
| `project` | 15 | Project CRUD, sync, roadmap |
| `plan` | 27 | Plan lifecycle, dependency graph, critical path |
| `task` | 16 | Task CRUD, dependencies, blockers, context, prompt |
| `step` | 6 | Step CRUD, progress tracking |
| `decision` | 12 | Decisions, semantic search, affects tracking, timeline |
| `constraint` | 5 | Plan constraints (performance, security, style) |
| `release` | 9 | Release management with tasks and commits |
| `milestone` | 10 | Milestones with progress and plan linking |
| `commit` | 9 | Git commit tracking, file history |
| `note` | 29 | Knowledge notes, semantic search, propagation |
| `workspace` | 12 | Multi-project workspaces, topology |
| `workspace_milestone` | 11 | Cross-project milestones |
| `resource` | 7 | Shared API contracts, schemas |
| `component` | 9 | Service topology and dependencies |
| `chat` | 24 | Chat sessions, messages, delegation |
| `feature_graph` | 10 | Feature graphs, auto-build from code |
| `code` | 54 | Code search, call graphs, impact analysis, communities, health, processes, shape of the files, bridge, topology firewall |
| `admin` | 44 | Sync, watch, Knowledge Fabric, neural maintenance, skills |
| `skill` | 15 | Neural skills detection, activation, export/import |
| `analysis_profile` | 4 | Edge/fusion weight presets for analysis |
| `protocol` | 27 | Protocol FSM: compose, simulate, run, route, transitions |
| `reasoning` | 2 | Reasoning trees from knowledge graph |

### Debug Logging

Enable debug logging with `RUST_LOG=debug`:

```json
{
  "mcpServers": {
    "project-orchestrator": {
      "command": "/path/to/mcp_server",
      "env": {
        "RUST_LOG": "debug",
        "NEO4J_URI": "bolt://localhost:7687",
        ...
      }
    }
  }
}
```

Logs are written to stderr (stdout is reserved for MCP protocol).

## Project Structure

```
docs/
├── setup/
│   └── installation.md      # Installation and configuration
├── integrations/
│   ├── claude-code.md       # Claude Code MCP setup
│   ├── openai.md            # OpenAI Agents SDK setup
│   └── cursor.md            # Cursor IDE setup
├── api/
│   ├── reference.md         # REST API documentation
│   └── mcp-tools.md         # MCP tools reference (22 mega-tools)
└── guides/
    ├── getting-started.md   # Tutorial for new users
    ├── multi-agent-workflow.md # Multi-agent coordination
    ├── knowledge-notes.md   # Knowledge Notes system guide
    ├── authentication.md    # JWT + Google OAuth guide
    └── chat-websocket.md    # Chat and events guide

src/
├── auth/
│   └── ...              # Authentication: JWT (HS256), Google OAuth2, middleware, extractors
├── config/
│   └── ...              # YAML configuration system with env var overrides
├── events/
│   └── ...              # EventBus broadcast, EventEmitter trait, NATS emitter, HybridEmitter, WebSocket notifications
├── api/
│   ├── mod.rs           # API module exports
│   ├── routes.rs        # The domains put together, under their layers: CORS, authentication, deadlines, read-only
│   ├── handlers.rs      # The state of the server, and the errors of the API
│   └── embedded_frontend.rs # Static SPA serving (rust-embed)
├── modules/
│   └── ...              # The domains served by this-rs: a file each, with its routes and its operations
├── chat/
│   ├── mod.rs           # Chat module exports
│   ├── config.rs        # ChatConfig (MCP server path, model, timeouts)
│   ├── manager.rs       # ChatManager — Nexus SDK orchestration
│   └── types.rs         # ChatRequest, ChatEvent, ChatSession, ClientMessage
├── mcp/
│   ├── mod.rs           # MCP module exports
│   ├── protocol.rs      # JSON-RPC 2.0 types
│   ├── tools.rs         # Mega-tool definitions (22 tools)
│   ├── handlers.rs      # Tool implementations
│   └── server.rs        # MCP server (stdio)
├── neo4j/
│   ├── client.rs        # Neo4j connection and queries
│   ├── models.rs        # Graph node types
│   ├── traits.rs        # GraphStore trait (178 methods)
│   ├── impl_graph_store.rs # Neo4j implementation
│   └── mock.rs          # MockGraphStore for testing (#[cfg(test)])
├── meilisearch/
│   ├── client.rs        # Meilisearch connection
│   ├── models.rs        # Search document types
│   ├── traits.rs        # SearchStore trait (24 methods)
│   ├── impl_search_store.rs # Meilisearch implementation
│   └── mock.rs          # MockSearchStore for testing (#[cfg(test)])
├── notes/
│   ├── mod.rs           # Notes module exports
│   ├── models.rs        # Note types (NoteType, NoteStatus, etc.)
│   ├── manager.rs       # NoteManager CRUD operations
│   ├── lifecycle.rs     # Staleness calculation, obsolescence detection
│   └── hashing.rs       # Semantic hashing for code anchors
├── parser/
│   ├── mod.rs           # CodeParser, SupportedLanguage, dispatch
│   ├── helpers.rs       # Shared utility functions
│   └── languages/       # Per-language extractors (18 languages, one module each)
├── plan/
│   ├── manager.rs       # Plan/Task CRUD operations
│   └── models.rs        # Plan/Task/Decision types
├── orchestrator/
│   ├── runner.rs        # Main orchestrator logic
│   ├── context.rs       # Agent context builder (includes notes)
│   ├── features.rs      # The feature graphs of a project, which follow its code
│   ├── upkeep.rs        # What keeps a project and the base up, for a person or for a protocol
│   └── watcher.rs       # File watcher for auto-sync
├── bin/
│   └── mcp_server.rs    # MCP server binary
├── test_helpers.rs      # mock_app_state(), test_project(), test_plan()...
├── lib.rs               # Library exports
├── setup_claude.rs      # Auto-configure Claude Code MCP (setup-claude command)
├── update.rs            # Self-update via GitHub Releases (update command)
└── main.rs              # CLI entry point

crates/po-contract/      # What the server answers, as types shared with the screens in Leptos
crates/po-scene/         # The 3D scenes that an agent describes (```iso-scene): checked, laid out, told at any moment, drawn (`still`)
front/                   # The screens in Leptos (WebAssembly, no npm), served under /next/ next to the
                         # React ones they replace one by one. Its own workspace: see front/README.md

tests/
├── api_contract.rs      # What the API answers for the domains of src/modules/ (no server, mock stores)
├── api_tests.rs         # HTTP API tests (29)
├── integration_tests.rs # Database tests (8)
└── parser_tests.rs      # Parser tests (48)
```

## Key APIs

### Plans & Tasks
- `GET /api/plans` - List plans with pagination and filters (see Query Parameters below)
- `POST /api/plans` - Create plan (with optional `project_id` to associate with project)
- `GET /api/plans/{id}` - Get plan details
- `PUT /api/plans/{id}/project` - Link plan to a project
- `DELETE /api/plans/{id}/project` - Unlink plan from project
- `GET /api/plans/{id}/next-task` - Get next available task
- `GET /api/plans/{id}/dependency-graph` - Get task dependency graph for visualization
- `GET /api/plans/{id}/critical-path` - Get longest dependency chain
- `POST /api/plans/{id}/tasks` - Add task (with title, priority, tags, acceptance_criteria, affected_files)
- `GET /api/tasks` - List all tasks across plans with pagination and filters (see Query Parameters below)
- `GET /api/tasks/{id}` - Get task details
- `PATCH /api/tasks/{id}` - Update task
- `POST /api/tasks/{id}/decisions` - Record decision

### Delegation
- `POST /api/plans/{plan_id}/tasks/{task_id}/delegate` - Give a task to an agent: a session of its own (`cwd`, and optionally `provider`, `model`, `custom_sections`, `execution_place`)
- `GET /api/execution-places?status=pending` - The places that wait for the person who asks
- `POST /api/execution-places/{id}/confirm`, `/reject` - What they answer; `GET /api/execution-places/{id}` reads one
- `GET /api/tasks/{task_id}/execution-places` - What became of the places of a task

### Task Dependencies
- `POST /api/tasks/{id}/dependencies` - Add dependencies after task creation
- `DELETE /api/tasks/{id}/dependencies/{dep_id}` - Remove a dependency
- `GET /api/tasks/{id}/blockers` - Get tasks blocking this task (uncompleted dependencies)
- `GET /api/tasks/{id}/blocking` - Get tasks blocked by this task

### Commits
- `POST /api/commits` - Create/register a commit
- `GET /api/tasks/{id}/commits` - Get commits linked to a task
- `POST /api/tasks/{id}/commits` - Link a commit to a task (RESOLVED_BY)
- `DELETE /api/tasks/{id}/commits/{hash}` - Take it away
- `GET /api/plans/{id}/commits` - Get commits linked to a plan
- `POST /api/plans/{id}/commits` - Link a commit to a plan (RESULTED_IN)
- `DELETE /api/plans/{id}/commits/{hash}` - Take it away

### Releases
- `POST /api/projects/{id}/releases` - Create a release for a project
- `GET /api/projects/{id}/releases` - List project releases
- `GET /api/releases/{id}` - Get release details with tasks and commits
- `PATCH /api/releases/{id}` - Update release (status, dates, title, description)
- `POST /api/releases/{id}/tasks` - Add task to release
- `DELETE /api/releases/{id}/tasks/{task_id}` - Remove it
- `POST /api/releases/{id}/commits` - Add commit to release

### Milestones
- `POST /api/projects/{id}/milestones` - Create a milestone for a project
- `GET /api/projects/{id}/milestones` - List project milestones
- `GET /api/milestones/{id}` - Get milestone details with tasks
- `PATCH /api/milestones/{id}` - Update milestone (status, dates, title, description)
- `POST /api/milestones/{id}/tasks` - Add task to milestone
- `DELETE /api/milestones/{id}/tasks/{task_id}` - Remove it
- `GET /api/milestones/{id}/progress` - Get completion percentage

### Roadmap
- `GET /api/projects/{id}/roadmap` - Get aggregated roadmap view with:
  - Milestones ordered by target_date with tasks and progress
  - Releases with status, tasks, and commits
  - Project-wide progress statistics
  - Full dependency graph across all tasks

### Steps (Subtasks)
- `GET /api/tasks/{id}/steps` - Get task steps
- `POST /api/tasks/{id}/steps` - Add step to task
- `PATCH /api/steps/{id}` - Update step status
- `GET /api/tasks/{id}/steps/progress` - Get step completion progress

### Constraints
- `GET /api/plans/{id}/constraints` - Get plan constraints
- `POST /api/plans/{id}/constraints` - Add constraint (performance, security, style, etc.)
- `DELETE /api/constraints/{id}` - Remove constraint

### Code Exploration
- `GET /api/code/search?q=...` - Semantic search (with ranking scores)
- `GET /api/code/symbols/{path}` - What a file holds (functions, structs, traits, enums, imports); a relative path is from the directory of `project_slug`
- `GET /api/code/references?symbol=...` - Find all references to a symbol
- `GET /api/code/dependencies/{path}` - File imports and dependents
- `GET /api/code/callgraph?function=...` - Function call graph, 404 when no function has this name
- `GET /api/code/impact?target=...` - What a change to a file, or to a function (`target_type=function`), may touch
- `GET /api/code/architecture` - Codebase overview (most connected files)
- `GET /api/projects/{slug}/code/map?folder=...` - The code seen from above: folders and files with their size, their commits and their imports, for the 3D scenes
- `POST /api/code/similar` - Find similar code (`{snippet}`)
- `GET /api/code/trait-impls?trait_name=...` - Find trait implementations
- `GET /api/code/type-traits?type_name=...` - Find traits for a type
- `GET /api/code/impl-blocks?type_name=...` - Get impl blocks for a type

### Bridge Subgraph & Topology Firewall
- `GET /api/code/bridge?source=...&target=...&project_slug=...` - Bridge subgraph between two nodes (bottlenecks, bridge score)
- `GET /api/code/topology/check?project_slug=...` - Check all topology rule violations
- `GET /api/code/topology/rules?project_slug=...` - List topology rules
- `POST /api/code/topology/rules` - Create topology rule (must_not_import, must_not_call, max_distance, max_fan_out, no_circular)
- `DELETE /api/code/topology/rules/{id}` - Delete topology rule
- `POST /api/code/topology/check-file` - Check if new imports would violate rules

### Analysis Profiles
- `GET /api/analysis-profiles?project_id=...` - List analysis profiles (edge/fusion weight presets)
- `POST /api/analysis-profiles` - Create analysis profile with custom edge_weights and fusion_weights
- `GET /api/analysis-profiles/{id}` - Get analysis profile details
- `DELETE /api/analysis-profiles/{id}` - Delete analysis profile

### Knowledge Notes
See the [Knowledge Notes Guide](docs/guides/knowledge-notes.md) for detailed documentation.

- `GET /api/notes` - List notes with filters (project_id, note_type, status, importance, tags)
- `POST /api/notes` - Create note (project_id, note_type, content, importance, tags)
- `GET /api/notes/{id}` - Get note details
- `PATCH /api/notes/{id}` - Update note (content, importance, status, tags)
- `DELETE /api/notes/{id}` - Delete note
- `GET /api/notes/search?q=...` - Semantic search across notes
- `GET /api/notes/context` - Get notes for entity (direct + propagated via graph)
- `GET /api/notes/needs-review` - List stale/needs_review notes
- `POST /api/notes/update-staleness` - Recalculate staleness scores
- `POST /api/notes/{id}/confirm` - Confirm note validity (reset staleness)
- `POST /api/notes/{id}/invalidate` - Mark note as obsolete
- `POST /api/notes/{id}/supersede` - Replace with new note
- `POST /api/notes/{id}/links` - Link note to entity
- `DELETE /api/notes/{id}/links/{type}/{entity}` - Unlink note from entity
- `GET /api/projects/{id}/notes` - List notes for a project

**Note Types:** `guideline`, `gotcha`, `pattern`, `context`, `tip`, `observation`, `assertion`, `rfc`

**Note Status:** `active`, `needs_review`, `stale`, `obsolete`, `archived`

**Importance Levels:** `critical`, `high`, `medium`, `low`

### Workspaces

Workspaces group related projects and provide shared context (cross-project milestones, resources, components).

**Workspace CRUD:**
- `GET /api/workspaces` - List workspaces with search/pagination
- `POST /api/workspaces` - Create workspace
- `GET /api/workspaces/{slug}` - Get workspace by slug
- `PATCH /api/workspaces/{slug}` - Update workspace
- `DELETE /api/workspaces/{slug}` - Delete workspace
- `GET /api/workspaces/{slug}/overview` - Overview with projects, milestones, resources, progress

**Workspace-Project Association:**
- `GET /api/workspaces/{slug}/projects` - List projects in workspace
- `POST /api/workspaces/{slug}/projects` - Add project to workspace
- `DELETE /api/workspaces/{slug}/projects/{id}` - Remove project from workspace

**Workspace Milestones (cross-project):**
- `GET /api/workspaces/{slug}/milestones` - List workspace milestones
- `POST /api/workspaces/{slug}/milestones` - Create workspace milestone
- `GET /api/workspace-milestones/{id}` - Get milestone with tasks
- `PATCH /api/workspace-milestones/{id}` - Update milestone
- `DELETE /api/workspace-milestones/{id}` - Delete milestone
- `POST /api/workspace-milestones/{id}/tasks` - Add task from any project
- `DELETE /api/workspace-milestones/{id}/tasks/{task_id}` - Remove it
- `GET /api/workspace-milestones/{id}/progress` - Get completion progress

**Resources (shared contracts/specs):**
- `GET /api/workspaces/{slug}/resources` - List resources
- `POST /api/workspaces/{slug}/resources` - Create resource reference
- `GET /api/resources/{id}` - Get resource details
- `DELETE /api/resources/{id}` - Delete resource
- `GET /api/resources/{id}/projects` - The projects that implement it, and those that use it
- `POST /api/resources/{id}/projects` - Link project (implements/uses)
- `DELETE /api/resources/{id}/projects/{implements|uses}/{project_id}` - Unlink it

**Components & Topology:**
- `GET /api/workspaces/{slug}/components` - List components
- `POST /api/workspaces/{slug}/components` - Create component
- `GET /api/components/{id}` - Get component
- `DELETE /api/components/{id}` - Delete component
- `POST /api/components/{id}/dependencies` - Add dependency
- `DELETE /api/components/{id}/dependencies/{dep_id}` - Remove dependency
- `PUT /api/components/{id}/project` - Map to project: one at most, the former is left
- `DELETE /api/components/{id}/project` - Unmap
- `GET /api/workspaces/{slug}/topology` - Full topology graph

**Resource Types:** `ApiContract`, `Protobuf`, `GraphqlSchema`, `JsonSchema`, `DatabaseSchema`, `SharedTypes`, `Config`, `Documentation`, `Other`

**Component Types:** `Service`, `Frontend`, `Worker`, `Database`, `MessageQueue`, `Cache`, `Gateway`, `External`, `Other`

### Query Parameters (Pagination & Filtering)

List endpoints (`GET /api/plans`, `GET /api/tasks`, `GET /api/projects/{id}/releases`, `GET /api/projects/{id}/milestones`, `GET /api/projects`, `GET /api/workspaces`) support:

**Pagination:**
- `limit` - Max items per page (default: 50, max: 100)
- `offset` - Items to skip (default: 0)
- `sort_by` - Field to sort by (e.g., "created_at", "priority", "title")
- `sort_order` - Sort direction: "asc" or "desc" (default: "desc")

**Filtering:**
- `status` - Comma-separated status values (e.g., "pending,in_progress")
- `priority_min` - Minimum priority (inclusive)
- `priority_max` - Maximum priority (inclusive)
- `search` - Search in title/description (plans, projects)
- `tags` - Comma-separated tags (tasks only)
- `assigned_to` - Filter by assigned agent (tasks only)
- `plan_id` - Filter by plan ID (tasks only)

**Response format (PaginatedResponse):**
```json
{
  "items": [...],
  "total": 42,
  "limit": 50,
  "offset": 0,
  "has_more": false
}
```

**Examples:**
```bash
# Plans paginés avec filtres
GET /api/plans?status=draft,in_progress&priority_min=5&limit=10&offset=0

# Toutes les tâches d'un agent
GET /api/tasks?assigned_to=agent-1&status=in_progress

# Milestones actifs
GET /api/projects/{id}/milestones?status=open&limit=5

# Recherche projets
GET /api/projects?search=orchestrator&limit=10
```

### Chat (WebSocket)

Conversational interface with Claude Code CLI via Nexus SDK. Uses WebSocket for real-time streaming.

**Session lifecycle:**
- `POST /api/chat/sessions` — Create session + send first message → `{ session_id, stream_url }`
- `GET /ws/chat/{session_id}` — WebSocket connection for real-time streaming
- `POST /api/chat/sessions/{id}/messages` — Send follow-up message (auto-resumes inactive sessions)
- `POST /api/chat/sessions/{id}/interrupt` — Interrupt current operation

**Session management:**
- `GET /api/chat/sessions` — List sessions (pagination, `project_slug` filter)
- `GET /api/chat/sessions/{id}` — Get session details
- `GET /api/chat/sessions/{id}/messages` — List message history (`offset`, or `around` a time)
- `GET /api/chat/sessions/{id}/work` — The open plans and tasks that it is about, and where they are
- `GET /api/chat/sessions/{id}/spilled/{key}` — A tool result that was too long for a model, whole
- `DELETE /api/chat/sessions/{id}` — Delete session (closes active process)

**WebSocket Event types:**
```
event: assistant_text    → {"content": "..."}
event: thinking          → {"content": "..."}
event: stream_delta      → {"content": "..."} (raw streaming text token)
event: streaming_status  → {"is_streaming": true|false} (stream state change)
event: tool_use          → {"id": "tu_1", "tool": "create_plan", "input": {...}}
event: tool_use_input_resolved → {"id": "tu_1", "tool": "...", "input": {...}} (full input resolved)
event: tool_result       → {"id": "tu_1", "result": {...}, "is_error": false}
event: permission_request → {"id": "pr_1", "tool": "...", "input": {...}}
event: input_request     → {"prompt": "...", "options": [...]}
event: result            → {"session_id": "...", "duration_ms": 5200, "cost_usd": 0.03}
event: error             → {"message": "..."}
```

**MCP Chat Tools (5):**
- `list_chat_sessions` — List sessions with project filter
- `get_chat_session` — Get session details
- `list_chat_messages` — List message history for a session
- `delete_chat_session` — Delete a session
- `chat_send_message` — Send message and wait for complete response (non-streaming)

### Authentication
- `GET /auth/providers` — How one signs in here (password, oidc)
- `POST /auth/login`, `/auth/register` — With a password: the root account, or one that somebody registered
- `GET /auth/oidc`, `POST /auth/oidc/callback` — With an account elsewhere (`/auth/google*` are their first names)
- `POST /auth/oidc/native/begin`, `/complete` — The same, from the desktop application
- `POST /auth/refresh`, `/auth/logout` — For the cookie: another token, or the end of the session
- `POST /auth/ws-ticket` — What opens a WebSocket for a client whose upgrades carry no cookie
- `GET /auth/me`, `/auth/mcp-tokens` — The account, and the tokens it gives to tools (protected; `scope`: `mcp:read`, `mcp:write`)
- `POST|DELETE /mcp`, `/oauth/*`, `/.well-known/oauth-*` — The tools for a program that is elsewhere (`remote_mcp.enabled`)

### Cockpit
- `GET /api/attention` — Everything that waits for somebody (workspace_slug filter)
- `GET /api/agents/live` — Every agent whose process is running
- `GET /api/activity/snapshot` — What runs now, by project or workspace, with the cursor of `/ws/activity`
- `GET /api/alerts` — What the server asks to look at, the most pressing first (project_id, workspace_slug)
- `POST /api/alerts/{id}/acknowledge` — Somebody has seen it (acknowledged_by, optional)

### Reports
- `POST /api/wake` — An agent says that its task is over, and which files it changed (`/hooks/wake` is the same)
- `POST /api/feedback` — What somebody thinks of a result, from -1 to 1 (a delivery is for a person to judge)
- `GET /api/feedback`, `GET /api/feedback/stats` — What was said since the server started
- `GET /api/retrieval-ledger` — What was looked for in what is known, and whether it was used
- `GET /api/reactor/status` — How the server follows what happens

### What is learnt
- `GET /api/epistemic/{id}/standing`, `/journal` — Whether a claim can be relied on, and every change to it
- `POST /api/epistemic/{id}/retract`, `/restore` — Withdraw a claim, or bring it back (cause required)
- `POST /api/epistemic/contradictions`, `/contradictions/resolve` — Two claims that cannot both hold
- `POST /api/epistemic/deductions` — Conclude from named premises
- `GET /api/episodes` — What the runs and the conversations of a project left (source: run, session, all)
- `POST /api/episodes/collect`, `/anonymize`, `/export-artifact` — One episode, without names, or all that a project can give
- `POST /api/reason`, `POST /api/reason/{id}/feedback` — A tree of what is known about a question, and what it was worth
- `GET /api/trajectories`, `/stats`, `/{id}`, `POST /api/trajectories/similar` — What the conversations did, step by step
- `GET|PUT /api/neural-routing/config`, `GET /status`, `PUT /mode`, `POST /enable`, `/disable` — The router that learns from it

### Sharing
- `GET /api/projects/{slug}/sharing`, `POST …/sharing/enable`, `/disable`, `GET|PUT …/sharing/policy` — What a project lets go
- `PUT /api/notes/{id}/sharing/consent` — What is said of one note: denied, it leaves in no exported skill
- `GET /api/projects/{slug}/sharing/preview`, `/suggest`, `/last-report` — What would leave, what is worth it, what keeps the rest
- `POST /api/projects/{slug}/sharing/retract`, `GET …/tombstones`, `/history` — What was taken back

### Documents
- `POST /api/documents` — Attach a file (multipart: `file`, and `project_id`, `session_id` or `entity_type` + `entity_id`)
- `GET /api/documents` — Those of a project, a conversation or an entity
- `GET /api/documents/{id}`, `/chunks`, `/raw`, `DELETE /api/documents/{id}` — One: what is known of it, its text, its bytes
- `GET /api/refs/search`, `/kinds` — What the `#` of the composer proposes
- `POST /api/figures` — The picture (SVG) of a diagram in the language of Mermaid; 400 says why it is none
- `POST /api/scenes/picture` — A 3D scene (`iso-scene`) as a picture (PNG), what its numbers name and what is hidden; 400 says all that is to be corrected

### Events WebSocket
- Opened by the session cookie or by `?ticket=` (`POST /auth/ws-ticket`); the client says `ready`, and is told `auth_ok`
- `GET /ws/events` — Every write, what moves in the graph, and the conversations of `?sessions=` (`entity_types`, `project_id`, `layers`)
- `GET /ws/activity` — The same as a journal, with the project of each event, from `?last_seq=`
- `GET /ws/chat/{session_id}` — A conversation, in both directions
- `GET /ws/run/{run_id}` — The execution of a plan, and what its agents say

### The Server Itself
- `GET /health`, `/api/version`, `/api/setup-status` — Whether it is well, which build it is, whether it was set up (public)
- `GET /api/diagnostics/resources` — The files and connections it holds open
- `GET /api/server/addresses` — Where a phone finds it: its public address, and those of its network when it listens to it
- `POST /api/update/check`, `/install`, `/restart` — The next release (a person only)

### Hooks of an Agent
- `GET /api/hooks/resolve-project?path=…` — The project of a file
- `GET /api/hooks/session-context?project_id=…` — What a session is told when it starts
- `POST /api/hooks/activate` — What the skills know of a call about to be made

### Sync & Watch
- `POST /api/sync` - Manual sync
- `POST /api/watch` - Start auto-sync
- `DELETE /api/watch` - Stop auto-sync

### Meilisearch Maintenance
- `GET /api/meilisearch/stats` - Get code index statistics
- `DELETE /api/meilisearch/orphans` - Delete documents without project_id

## Development Guidelines

1. **Axum 0.8 syntax**: Routes use `{param}` not `:param`
2. **Error handling**: Use `anyhow::Result` and `AppError` for HTTP errors
3. **State**: `ServerState` contains `orchestrator`, `watcher`, and `chat_manager`
4. **Tests**: All API tests require the server running on port 8080
5. **File extensions**: Parser supports 18 languages (the list is `SupportedLanguage::from_extension`, src/parser/mod.rs):
   - Rust: `.rs`
   - TypeScript/JavaScript: `.ts`, `.tsx`, `.js`, `.jsx`
   - Python: `.py`
   - Go: `.go`
   - Java: `.java`
   - C: `.c`, `.h`
   - C++: `.cpp`, `.cc`, `.cxx`, `.hpp`, `.hxx`
   - Ruby: `.rb`
   - PHP: `.php`
   - Kotlin: `.kt`, `.kts`
   - Swift: `.swift`
   - Bash: `.sh`, `.bash`
   - C#: `.cs`
   - Scala: `.scala`
   - Zig: `.zig`
   - HCL/Terraform: `.tf`, `.tfvars`
   - Dart: `.dart`
   - Svelte: `.svelte` — Svelte grammar + TypeScript injection, see docs/diagrams/po-svelte-indexing.mmd

## Testing

```bash
# All tests use mock backends (no Docker required for unit tests)
cargo test                     # 1992 tests passing
```

## Neo4j Graph Relationships

The knowledge graph uses these relationships:

### Code Structure
- `(Project)-[:CONTAINS]->(File)` - Project contains files
- `(File)-[:CONTAINS]->(Function|Struct|Trait|Enum|Import)` - File contains symbols
- `(File)-[:IMPORTS]->(File)` - File imports another file (resolved from `crate::`, `super::`, `self::`)
- `(Function)-[:CALLS]->(Function)` - Function calls another function
- `(Impl)-[:IMPLEMENTS_FOR]->(Struct|Enum)` - Impl block for a type
- `(Impl)-[:IMPLEMENTS_TRAIT]->(Trait)` - Impl implements a trait (local or external)

### External Traits
External traits (from std, serde, tokio, etc.) are automatically created when:
- A struct/enum uses `#[derive(Debug, Clone, Serialize, ...)]`
- An explicit `impl Trait for Type` references an external trait

External Trait nodes have:
- `is_external: true`
- `source`: The crate name (std, serde, tokio, axum, anyhow, tracing, unknown)

### Plans
- `(Project)-[:HAS_PLAN]->(Plan)` - Project has plans
- `(Plan)-[:HAS_TASK]->(Task)` - Plan contains tasks
- `(Task)-[:HAS_STEP]->(Step)` - Task has steps
- `(Task)-[:DEPENDS_ON]->(Task)` - Task dependencies
- `(Plan)-[:CONSTRAINED_BY]->(Constraint)` - Plan constraints
- `(Task)-[:INFORMED_BY]->(Decision)` - Decisions made during task

### Commits
- `(Task)-[:RESOLVED_BY]->(Commit)` - Commit that resolves a task
- `(Plan)-[:RESULTED_IN]->(Commit)` - Commits generated by a plan

### Releases & Milestones
- `(Project)-[:HAS_RELEASE]->(Release)` - Project has releases
- `(Project)-[:HAS_MILESTONE]->(Milestone)` - Project has milestones
- `(Release)-[:INCLUDES_TASK]->(Task)` - Tasks included in a release
- `(Release)-[:INCLUDES_COMMIT]->(Commit)` - Commits included in a release
- `(Milestone)-[:INCLUDES_TASK]->(Task)` - Tasks included in a milestone

### Chat Sessions
- `(Project)-[:HAS_CHAT_SESSION]->(ChatSession)` - Project has chat sessions

### Workspaces
- `(Project)-[:BELONGS_TO_WORKSPACE]->(Workspace)` - Project is in a workspace
- `(Workspace)-[:HAS_WORKSPACE_MILESTONE]->(WorkspaceMilestone)` - Workspace has cross-project milestones
- `(WorkspaceMilestone)-[:INCLUDES_TASK]->(Task)` - Milestone includes tasks from any project
- `(Workspace)-[:HAS_RESOURCE]->(Resource)` - Workspace has shared resources
- `(Project)-[:IMPLEMENTS_RESOURCE]->(Resource)` - Project is a provider of the resource
- `(Project)-[:USES_RESOURCE]->(Resource)` - Project consumes the resource
- `(Workspace)-[:HAS_COMPONENT]->(Component)` - Workspace has topology components
- `(Component)-[:MAPS_TO_PROJECT]->(Project)` - Component's source code
- `(Component)-[:DEPENDS_ON_COMPONENT {protocol, required}]->(Component)` - Component dependencies

### Knowledge Notes
- `(Note)-[:ATTACHED_TO]->(File|Function|Struct|Trait|Module|Project|Workspace)` - Note is attached to an entity
- `(Note)-[:ATTACHED_TO]->(Task|Plan|Resource|Component)` - Note is attached to planning or workspace entities
- `(Note)-[:SUPERSEDES]->(Note)` - Note replaces an older note
- `(Note)-[:DERIVED_FROM]->(Note)` - Note extends another note

Notes attached to a Workspace automatically propagate to all projects in that workspace with a relevance decay factor (0.8).

Note nodes have:
- `note_type`: guideline, gotcha, pattern, context, tip, observation, assertion
- `status`: active, needs_review, stale, obsolete, archived
- `importance`: critical, high, medium, low
- `staleness_score`: 0.0 - 1.0 (auto-calculated based on time decay)
- `scope_type`, `scope_path`: hierarchical scope (project, module, file, function)

### Knowledge Fabric (multi-layer graph)
- `(Commit)-[:TOUCHES {additions, deletions}]->(File)` - Commit modifies a file
- `(File)-[:CO_CHANGED {weight, count}]->(File)` - Files frequently modified together
- `(Note)-[:SYNAPSE {weight}]->(Note)` - Neural connections between notes (spreading activation)
- `(Decision)-[:AFFECTS]->(File|Function)` - Architectural decision impacts code
- `(ChatSession)-[:DISCUSSED]->(File|Function)` - Files discussed in a conversation

### Neural Skills
- `(Skill)-[:HAS_MEMBER]->(Note|Decision)` - Skill contains knowledge members
- Skills are emergent knowledge clusters with energy, cohesion, and trigger patterns
- Spreading activation reinforces SYNAPSE weights between co-activated notes

## Meilisearch Indexing

### Code Index (`code`)
- `symbols` - Function/struct/trait names (highest search priority)
- `docstrings` - Documentation strings for semantic search
- `signatures` - Function signatures
- `path` - File path
- `imports` - Import paths
- `project_id`, `project_slug` - Required for project scoping

Note: Full file content is NOT stored in Meilisearch. Use Neo4j for structural queries.

### Notes Index (`notes`)
- `content` - Note text (highest search priority)
- `tags` - Categorization tags
- `scope_path` - Entity scope path
- `anchor_entities` - Linked entities
- `note_type`, `status`, `importance` - Filterable attributes
- `staleness_score`, `created_at` - Sortable attributes

## Common Tasks

### Adding a new API endpoint

1. The domain is in `src/modules/` (served by this-rs): add its route and its operation to its module, and what it must answer to `tests/api_contract.rs`. The steps below are for a domain that is not there yet.
2. Add handler in `src/api/handlers.rs`, and its route in `src/api/routes.rs`
3. Add tests in `src/api/<feature>_tests.rs` (in-process router from `test_helpers::router_with_auth`, mock stores) — the living pattern since 2026-10 (`list_routes_tests.rs`, `chat_times_tests.rs`, `refs_ws_tests.rs`, `retrieval_ledger_tests.rs`…); `tests/api_tests.rs` is the historical suite and receives no new route

### Adding a new language to parser

1. Add tree-sitter grammar to `Cargo.toml`
2. Create extractor in `src/parser/languages/{lang}.rs`
3. Re-export in `src/parser/languages/mod.rs`
4. Add to `SupportedLanguage` enum in `src/parser/mod.rs`
5. Update `from_extension()` and `tree_sitter_language()` methods
6. Add dispatch in `parse_file()` match
7. Add tests in `tests/parser_tests.rs`

### Modifying Neo4j schema

1. Update models in `src/neo4j/models.rs`
2. Update queries in `src/neo4j/client.rs`
3. Add migration if needed (manual Cypher)
