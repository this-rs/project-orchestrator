# Contributing to Project Orchestrator

Thank you for your interest in contributing to Project Orchestrator! This document provides guidelines and instructions for contributing.

## Getting Started

### Prerequisites

- Rust 1.75 or later
- Docker and Docker Compose
- Git

### Setting Up the Development Environment

1. **Clone the repository**
   ```bash
   git clone https://github.com/this-rs/project-orchestrator.git
   cd project-orchestrator
   ```

2. **Start the backend services**
   ```bash
   docker compose up -d
   ```

3. **Build the project**
   ```bash
   cargo build
   ```

4. **Run tests**
   ```bash
   cargo test
   ```

## Development Workflow

### Code Style

- Run `cargo fmt` before committing to ensure consistent formatting
- Run `cargo clippy -- -D warnings` to catch common mistakes
- Follow Rust naming conventions (snake_case for functions/variables, PascalCase for types)

### Testing

- Write tests for new functionality
- Ensure all tests pass before submitting a PR: `cargo test`
- **Unit tests** use mock backends (`MockGraphStore`, `MockSearchStore`) — no external services needed
- **Integration tests** require Neo4j and Meilisearch running
- **Store conformance** (`tests/store_conformance.rs`): one set of `GraphStore` checks run
  against every backend (`mock::*` and `neo4j::*`). A new backend adds a `StoreFactory` and one
  macro call; a mock/Neo4j divergence goes in `EXPECTED_DIVERGENCES` (Neo4j is the reference)
  until the mock is fixed. Point `NEO4J_URI` at a disposable instance, never a development one.
- Current test count: **1992 tests** (unit + integration)

### Commit Messages

Follow conventional commit format:

```
type(scope): description

[optional body]

[optional footer]
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `test`: Adding or updating tests
- `refactor`: Code refactoring
- `chore`: Maintenance tasks

Examples:
```
feat(workspace): add multi-project support
fix(neo4j): handle connection timeout gracefully
docs(api): update REST endpoint documentation
test(mcp): add unit tests for workspace handlers
```

## Git Workflow

### Branch naming

| Prefix | Use |
|---|---|
| `docs/<domain>` | documentation and diagrams only for a domain |
| `fix/<domain>-<subject>` | bug fix |
| `test/<domain>-<subject>` | tests only |
| `chore/<subject>` | tooling, CI, maintenance |

### One PR = one vertical slice

A pull request carries a complete slice: the fix, a regression test that
**fails without the fix** (paste the failing command and output in the PR),
the updated diagram under `docs/diagrams/<name>.mmd` (or an explicit
`Diagram-Unchanged: <name> — <reason>`), and the documentation. Diagram-only
PRs describing unverified code are not accepted. The PR template checklist
must be fully ticked; an unticked box means the PR is not mergeable.

Always report coverage as two figures when both exist: **raw** and **gated**
(see `docs/COVERAGE.md`). Never exclude code from coverage to make a number pass.

### Pushing

Never push directly to `main`. Push your branch with an explicit refspec:

```bash
git push origin HEAD:refs/heads/<branch>
```

Do not create releases, tags or version bumps in a feature PR.

### Build directory per worktree

When you use several `git worktree`s, give each one its own build directory so
they never contend for the same Cargo lock or invalidate each other's cache:

```bash
export CARGO_TARGET_DIR=/path/to/target-<worktree-name>
```

### Pre-push hooks

Make sure the Rust toolchain is on the `PATH` before pushing, otherwise the
pre-push hooks cannot find `cargo`:

```bash
PATH=$HOME/.cargo/bin:$PATH git push origin HEAD:refs/heads/<branch>
```
Never bypass the hooks with `--no-verify`.

### Patch coverage gate

`codecov.yml` enforces a patch coverage target (currently 95%) on the lines a
PR adds or modifies. The target lives in a single place (`coverage.status.patch.default.target`)
and is meant to ratchet 80% -> 95% -> 100%.

On top of it, `src/refs/` has a BLOCKING gate in the `coverage` job
(`scripts/lcov_gate.rs`, std only): every file under the directory is read from
disk, must appear in the merged lcov and reach 90% of its non-test lines, and the
pure decision modules (`access.rs`, `validate.rs`, `registry.rs`) must reach
100%. Lines from the first `#[cfg(test)]` of a file onwards are not counted.
Add a directory to the gate by extending that step; never by adding an `ignore`
entry to `codecov.yml`.

The same bar is enforced by a SECOND blocking gate, `scripts/patch_coverage.rs`
(std only), so a red `codecov/patch` is never the first time you hear about it:
it reads the merged lcov and the git diff, and it NAMES the uncovered lines.
Run it locally before pushing, with any lcov you have (a unit-test-only report
is a lower bound — if it passes, the CI passes):

```bash
cargo llvm-cov --lib --lcov --output-path lcov.info --no-fail-fast
rustc -O scripts/patch_coverage.rs -o /tmp/patch_coverage
/tmp/patch_coverage lcov.info --base origin/main --min 95
```

It prints, per file, the ranges still to cover
(`49.67%  src/api/ws_activity_handler.rs (229/461 lines) uncovered: 111-126,128-143`).
A line that the report does not instrument (comment, blank, declaration) is never
counted as covered, and a file absent from the report can never raise the number.

## Pull Request Process

1. **Create a branch** from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```

2. **Make your changes** and commit them with clear messages

3. **Ensure CI passes**:
   - `cargo fmt --check`
   - `cargo clippy -- -D warnings`
   - `cargo test`

4. **Push your branch** (see *Pushing* above) and create a Pull Request, filling in the PR template

5. **PR Description** should include:
   - Summary of changes
   - Related issue numbers (if any)
   - Testing instructions

## Project Structure

```
src/
├── api/           # REST API handlers and routes (13 files)
├── auth/          # Authentication: JWT, Google OAuth, middleware
├── chat/          # Chat system: WebSocket, sessions, Claude integration
├── config/        # YAML configuration system with env var overrides
├── events/        # Event bus: CRUD notifications via WebSocket + NATS inter-process sync
├── mcp/           # MCP server and tool definitions (22 mega-tools)
├── neo4j/         # Neo4j client, models, GraphStore trait + mock
├── meilisearch/   # Search client, SearchStore trait + mock
├── parser/        # Tree-sitter code parsing (16 languages)
├── plan/          # Plan and task management
├── notes/         # Knowledge notes system
├── orchestrator/  # Core orchestration logic
└── workspace/     # Multi-project workspace support

tests/
├── api_contract.rs      # What the API answers for the domains of src/modules/ (no server, mock stores)
├── api_tests.rs         # REST API integration tests
├── workspace_tests.rs   # Workspace integration tests
├── integration_tests.rs # Database integration tests
└── parser_tests.rs      # Parser unit tests
```

> **Note:** The project has 1992 tests total, including unit tests with mock backends (no external services required).

## Adding New Features

### Adding a New MCP Tool

1. Define the tool in `src/mcp/tools.rs`
2. Implement the handler in `src/mcp/handlers.rs`
3. Register the tool in the appropriate `*_tools()` function
4. Add tests for the new tool

### Adding a New Language Parser

1. Add the tree-sitter grammar to `Cargo.toml`
2. Create an extractor in `src/parser/languages/`
3. Update `SupportedLanguage` enum in `src/parser/mod.rs`
4. Add tests in `tests/parser_tests.rs`

### Adding a New REST Endpoint

1. If its domain is in `src/modules/` (served by this-rs), add the route and its operation to that module, and what it must answer to `tests/api_contract.rs`. The next two steps are for a domain that is not there yet
2. Add the handler in `src/api/handlers.rs` or the appropriate handler file (`auth_handlers.rs`, `chat_handlers.rs`, etc.), and register its route in `src/api/routes.rs` (mark as public or protected)
3. Add its tests in `src/api/<feature>_tests.rs` (router of `test_helpers`, mock stores)
4. If adding an MCP tool, also update `src/mcp/tools.rs` and `src/mcp/handlers.rs`

## Reporting Issues

When reporting issues, please include:

- A clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Rust version, etc.)
- Relevant logs or error messages

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on the code, not the person
- Help others learn and grow

## Questions?

If you have questions, feel free to:

- Open a GitHub Discussion
- Check existing issues for similar questions
- Review the documentation in `docs/`

Thank you for contributing!
