# Authorized developer context across harnesses

This contract complements the function matrix in `engines.md`. A successful tool call
must have the same **authorized** developer context, not identical unrestricted access.

PO references: plan `5ad54c48-6317-4dc0-ad99-096242cc038d`, HOST-CONTRACT
`2ac4c7ab-ee07-4ec5-8c75-d82acc5e50d4`, RFC `363d2d7a-f4f7-4469-a803-8521e3db5d26`.
The audit is evidence of a starting state, not proof that the implementation is delivered.

## Independent axes

| Axis | Contract | Must not imply |
|---|---|---|
| HOME / configuration | Keep the isolated shell HOME; explicitly grant required host configuration | Entire host HOME restored |
| Executable discovery | Apply the operator PATH consistently to local harnesses; resolve tools with the same policy | Execute a project-controlled login helper accidentally |
| Tooling environment | Pass only validated names already authorized at the parent process boundary through the final shell filter | Inherit server/provider credentials or arbitrary shell startup variables |
| SSH as a tool | Pass an authorized agent socket and tooling context when available | Implicit agent forwarding to another machine |
| SSH as provider transport | Keep pinned identity/host and explicit remote policy | Read local aliases, ProxyJump or personal SSH config automatically |
| Proxy / certificates | Preserve explicitly allowed proxy/certificate context through both environment filters | A global network grant |
| Network | A distinct configured/approved axis, not inferred from Trust | Disable sandboxing to make a connection work |
| Roots | Validate effective paths before execution and preserve the authorized perimeter | Authorize a symlink target merely because the alias was named |
| Diagnostics | Distinguish absent, not transmitted, denied and unknown, without secret values | Call an installation/policy/adapter gap a model limitation |

## First implementation seam

`NEXUS_TOOLS_ENV_INHERIT` carries comma-separated **names**, never values. The backend
intersects its existing `CHILD_ENV_TOOLING` and SDK base environment policy with
`nexus_tools::shell::INHERITABLE_TOOLING_ENV`. The MCP launcher must independently allow
the actual variables. The shell validates the names again, keeps `env_clear()` and
its isolated HOME. Invalid names fail closed. HTTP tools must not accept one session's
grant as a server-wide environment policy.

Host git/gh mirroring keeps its separate explicit credential seam. Neither `GH_TOKEN`,
provider API keys, `HOME`, nor `BASH_ENV` may enter through the tooling-name seam. Allowed
proxy URLs can contain credentials: never print their values or confuse name validation
with permission to disclose contents.

Nexus executable discovery landed in `665528cb` (#166). Consume that revision rather than
copying the old uncommitted PATH patch from a different checkout.

## Initial harness matrix (before the remaining HOST tasks)

| Harness | HOME | Final shell filter | Network / roots | SSH transport |
|---|---|---|---|---|
| Claude Code local | Real host HOME | CLI + explicit host policy | CLI policy | Not applicable |
| Native HTTP | Isolated shell HOME | SDK launcher + MCP + nexus-tools | Tool policy; no claimed OS sandbox | Not applicable |
| Codex | Isolated HOME; shared Codex login directory is separate | SDK launcher + Codex | Explicit app-server sandbox / approvals | Not applicable |
| ACP | Isolated HOME | SDK launcher + the negotiated agent | Agent-specific; discover and measure | Not applicable |
| Claude Code remote | Remote account | Explicit transport and remote process policy | Remote policy | Pinned host/key, no implicit forwarding |

Do not infer OpenSSH behavior solely from `$HOME`: it can resolve the user's directory
through the account database. Do not equate protocol schema presence with runtime support.

## Required fixtures and assertions

1. Service PATH containing only system bins, plus an explicitly configured custom bin:
   opening, delegation, provider switch and resume all find the same authorized tools.
2. Fake SSH socket/helper and marker variables: a granted tooling name survives both
   filters, an ungranted/absent name does not; HOME and unrelated secrets never leak.
3. Config files in temporary HOME/XDG directories and fake git/gh helpers: successful
   mirroring, missing executable, failed command and timeout produce bounded causes.
4. Internal/external/dangling/moved symlink targets: no new writable perimeter; a scope
   that cannot be represented fails before the first command with an explicit error.
5. Network allow/deny/expired approval and proxy/certificate context in Ask/Trust/Plan:
   credentials available does not imply network authorized.
6. Local versus remote SSH: local agent/tooling grant never silently becomes forwarding.

Use synthetic markers, not real secrets, in deterministic tests. A real authenticated
smoke test is separate, non-destructive and requires the appropriate approval. Every
result records harness/provider/model/version and configuration. Unknown cells are not
conformant cells. The final gate also verifies the backend pin and distributed binary;
a source-only correction does not establish parity in the user's installation.

## Native gh mirror diagnostics (wave 2)

The native attachment keeps the existing explicit default-host mirror. The helper is selected
from absolute operator/SDK search directories and runs with a clean environment, the host HOME,
non-interactive stdin and a five-second timeout. The final shell retains its private HOME. No
new environment grant, host, account or remote SSH forwarding is introduced by this change.

Failures are value-free `HostAuthError` variants, retained on `Attachment` and as stable codes
in `SessionSpec.extensions["host_context_diagnostics"]`:

| Code | Meaning |
|---|---|
| `host_gh_not_found` | No runnable helper in the searched absolute directories |
| `host_gh_launch_failed` | The selected helper could not start |
| `host_gh_login_unavailable` | The helper exited unsuccessfully; this is not proof of logout |
| `host_gh_timeout` | The helper did not finish in time |
| `host_gh_invalid_output` | Output is not a single usable credential |
| `host_gh_empty_token` | Successful helper returned no credential |

Only codes are retained with the launch; helper output and internal paths never enter the
errors. These launch extensions are **not yet a user-visible UI diagnostic**. Failed mirroring
does not fail the whole session, and no empty credential is injected. Explicit credentials in
`nexus-tools` environment policies are also omitted from `Debug`; names remain available.

This does **not** close HOST-AUTH: XDG Git configuration precedence, `~` in included Git configs,
explicit GH_CONFIG_DIR/account/Enterprise routing, Codex/ACP-owned shell context and the actual
shipped binary still need separate implementation/verification. Do not equate an isolated
HOME's missing login with a missing host login, and do not send an Enterprise credential as a
generic `GH_TOKEN`. Synthetic helper tests do not attest a real authenticated connection.

## Roots — delivered state (HOST-ROOTS, 04/12/2026)

Fixture 4 of the list above is now exercised. What the code does, and what it does **not**:

| Case | Declared | Effective | Behaviour |
|---|---|---|---|
| alias of an existing directory (internal or external) | the alias | the directory it names | kept, handed in its effective spelling, and said in the opening's `notices` |
| absent / dangling alias / moved target / not a directory | — | none | **explicit** root (a caller's extra directory): the opening is refused by name — HTTP 422 `root_unrepresentable`, not retryable; **workspace-derived** root: left out and said (a member on another machine, measured on the obrain DGX path) |
| any of the above whose target is a denied place | — | a place no file tool may reach | refused: naming an alias never grants its target (the denial list is judged on the effective path) |
| session working directory | kept exactly as declared | resolved by the harness before its first tool | not rewritten here — see below |

**Why the working directory is not rewritten at this seam.** Canonicalizing it here was tried on
2026-12-04 and measured wrong: this module's own neighbours compare a session's `cwd` with a
project's `root_path` (both declared), so canonicalizing one side made a session lose its own
project and the graph hooks returned no context
(`chat::agent_e2e_tests::parity::the_graph_hooks_answer_after_a_tool_and_before_a_compaction`).
The permission perimeter is unchanged either way: the effective path names the same inode.

Hooks: `crate::chat::envelope::{effective_path, denied_place, RootRejection, resolve_harness_root}`
and `ChatManager::resolve_add_dirs` (`ResolvedAddDirs`).

Tests (red without / green with replayed): `chat::envelope::tests` 46 (8 of them new: symlinked
root, external alias, denied alias, absent/dangling, moved target, file), and
`test_resolve_add_dirs_{explicit, resolves_a_symlinked_project_root, refuses_a_dangling_explicit_root,
workspace, workspace_not_found, empty}`. Bypassing `resolve_harness_root` turns 10 tests red while
the 42 pre-existing envelope tests stay green.

Not covered here: whether a real `codex app-server` sandbox then accepts the writes. The Nexus
side resolves the roots before its first tool (`agent::roots`) and is proven against `fake_codex`
only; the real-instance attestation belongs to the parity gate.
