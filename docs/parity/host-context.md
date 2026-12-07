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

## Roots — extra directories at opening only (HOST-ROOTS, 04/12/2026)

This slice resolves local `extra_dirs` when a session opens. It does **not** close the whole
roots contract or attest a shipped binary. It imports the opening-only change `c3a4b476` and
its historical documentation `54046f68`; no neutral-root, restart, resume or cascade work is
included. PO task `e6f6637c-699d-4068-ac58-7c9ff9a1f4f9`, slice decision
`ca725887-4cca-426c-92aa-7051056e08cb`.

| Opening case | Result |
|---|---|
| existing extra directory, including an internal/external alias | validate the effective target against the host deny list and hand the effective spelling to the harness |
| absent / dangling alias / moved target / not a directory | explicit extra directory: refuse opening with HTTP 422 `root_unrepresentable`, not retryable; workspace-derived directory: omit it and give a notice |
| effective target is a denied place | refuse an explicit directory, or omit a workspace-derived directory; the user-facing reason repeats only the declared spelling, not a hidden denied target |
| child inherits a workspace | apply the existing parent clamp before producing notices; an alias removed from the final grant is not announced as reachable |
| session working directory | backend `cwd` stays declared for project lookup and graph hooks; this change does not add a backend effective-cwd proof |

Canonicalizing backend `cwd` at this seam previously hid a session's project from its graph
hooks, whose lookup compares declared `cwd` and project `root_path`
(`chat::agent_e2e_tests::parity::the_graph_hooks_answer_after_a_tool_and_before_a_compaction`).
The SDK's separate Codex roots seam is present in public Nexus `96e93e7e`; its synthetic
`fake_codex` evidence is not evidence that a real Codex sandbox accepts these writes.

Hooks: `crate::chat::envelope::{effective_path, denied_place, RootRejection,
resolve_harness_root}`, `ChatManager::resolve_add_dirs` and `ResolvedAddDirs`. Both opening
paths keep their own engine notices after the root notices. ACP's lack of extra-directory
support and remote engines' path semantics are unchanged, not solved by this slice.

**Evidence boundary.** The original author reported 368 green tests for the original
opening lot and a resolver-bypass counterexample with 10 red tests. Those are historical
results for the original source, **not** validation of this integration on public PR1416.
The integration adds guards for Unix-only symlink fixtures and two real manager-opening
fixtures: a denied workspace alias does not disclose its target, and a child's final grant,
provider spec and notices agree after the existing parent clamp. Their compilation, execution
and discriminating mutations must be checked on the new integration revision before claiming
success; source review or formatting alone is not test execution.

**Remaining limits.** No proof is added for old stored roots, resume/provider switch,
neutral-root lifecycle, restart ownership, deletion/cascade, distant/SSH roots or real Codex
Seatbelt writes. The existing parent clamp still fails closed if a parent's stored spelling
can no longer establish that a resolved directory is within its roots; this slice does not
repair or broaden that boundary. Canonicalization at opening is not a durable identity or a
TOCTOU guarantee against later filesystem replacement. These limits remain separate work.
