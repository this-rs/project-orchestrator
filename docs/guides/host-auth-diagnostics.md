# Host-auth launch diagnostics

Scope: source contract for task `dfe43693-ef4e-4669-bfd0-acf5b4dc06a3`,
step `3358af10-3200-4543-9f61-263203e95020`, decision
`84a1e6de-efd6-427b-9d64-e7ec94f88ce0` and RFC
`363d2d7a-f4f7-4469-a803-8521e3db5d26`. Actual validation status belongs to
the test/CI/PR evidence for the exact commit, not to this contract description.

## Boundary and wire form

The existing host gh helper produces six value-free error codes. Its existing
backend-built `SessionSpec.extensions["host_context_diagnostics"]` can carry:

- `host_gh_not_found`
- `host_gh_login_unavailable`
- `host_gh_launch_failed`
- `host_gh_timeout`
- `host_gh_invalid_output`
- `host_gh_empty_token`

The manager copies only this closed allowlist before moving the spec into
provider open/resume. Unknown codes, nested objects and raw details are discarded;
repeated codes are deduplicated and the typed list has at most six distinct
values. The handle owns the resulting launch facts. It stamps them on every
SystemInit it emits, replacing even a known code supplied by an incoming event.
A provider event is not an authority on the backend's host credential context.
No other extension, helper output, path, domain, account or credential is copied.

The additive SystemInit field is an optional-on-wire array:

```json
{"host_context_diagnostics":["host_gh_login_unavailable"]}
```

An old event defaults to the empty list; an empty list is omitted when written.
It does not establish authentication success or shell-context confirmation.
The same stamped event is broadcast and persisted using the existing path;
reading its event replay does not rerun gh or binary discovery. The full/minimal
wire-contract examples and their checksums project this shape. The real Rust
generator test must verify that projection against the exact published commit.

## What does not change

This field is operational, not a model/provider capability or a new permission.
It does not change the helper argv, five-second timeout, discovery, token seam,
environment, HOME isolation, Git/XDG configuration, domain/account selection,
SSH forwarding, host keys, networking or trust. No rendering-time lookup or
second authentication probe is added. Neither an empty diagnostic nor a healthy
provider means the shell is authenticated.

Open/resume construction uses the same source projection, but the measured
baseline fixture covers opening, not every resume/restart path. A provider that
never emits SystemInit has no new bootstrap notice here. Session-node readback
is not extended with these diagnostics. The old-binary
`host_shell_context_unconfirmed` warn is still not one of these six codes.
Frontend rendering, the installed binary and real gh/SSH/account behavior remain
separate work: this transport alone does not attest an on-screen message or
HOST-AUTH parity. No G1 image diagnostic or PATH-health branch is imported.

## Validation selection, not execution evidence

The unchanged 339-line baseline contains eight tests: its recorded baseline
on470 had five causal missing-wire assertions and three green controls. Positive
acceptance requires all eight green on the exact candidate, not transfer of that
historical result. New tests exercise the six-code allowlist, legacy serialization,
unknown wire rejection and overriding a forged incoming code with backend facts.
The mapper regression explicitly binds the diagnostic list in its exhaustive
SystemInit pattern and expects it empty: the provider mapper does not originate
backend host-auth facts. This test-only adaptation does not change the 339-line
causal baseline, the runtime or its expectations. Source review is not a Rust
compilation, a strict-Clippy result or positive execution evidence.
Use the isolated parent-owned runner, closed HOME/XDG and SDK96e fake bundle;
never start a second Rust slot or run an operator helper for this check.

```sh
cargo test --locked --offline --lib chat::manager::host_auth_diagnostic_tests:: -- --test-threads=1
cargo test --locked --offline --lib chat::agent_runtime::adopt_tests::only_backend_launch_causes_can_appear_on_system_init -- --exact
cargo test --locked --offline --lib chat::types::tests::host_context_launch_extension_keeps_only_the_six_typed_codes -- --exact
cargo test --locked --offline --lib chat::types::tests::host_context_wire_codes_reject_arbitrary_provider_details -- --exact
cargo test --locked --offline --lib chat::types::tests::legacy_system_init_omits_host_context_diagnostics_and_still_round_trips -- --exact
cargo test --locked --offline --lib chat::wire_contract:: -- --test-threads=1
```

The first selection runs only temporary fake helpers; the missing-gh cause is
not forced because existing fallback discovery might find the real host gh.
Pure allowlist coverage of that sixth code is not an executed missing-gh probe.
Counts describe top-level names, not loop iterations or nested child tests.
