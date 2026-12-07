# Image refusal diagnostic (G1 / IMAGES57ff)

**Scope: source contract.** Validation status comes from test/CI/PR evidence linked to the exact commit, not from this description. RFC `8ff94015-2195-47d8-9a5c-c2ad34bca6cd`, decision `4d89b1d1-025f-4c38-af32-138225b2aef2`, task `6fa2b683-6542-40e6-adf7-3b7213473be9`.

## Additive wire contract

An agent's rejected image operation keeps its existing `type: error`, message,
`code: images_refused` and `reason: unsupported`. It may additionally carry:

```json
{"image_diagnostic":{"evidence":{"images":true,"images_source":"reported"}}}
```

`ImageDiagnostic` and `ImageEvidence` are typed. `images_source` reuses the SDK's
six origins: `unknown`, `adapter`, `catalog`, `reported`, `configured`, `probed`.
A declaration is not a successful vision measurement. A refused operation does
not turn an advertised `true` into `false` or identify its technical cause.

The `open_turn` path copies these two fields **from the actual AgentSession**
immediately before calling its `send_turn`, after the existing image routing,
`set_model` and admission work. There is no await between capture and the call,
no reread after refusal, and no new provider lookup, catalogue, health call,
probe, quota reservation or routing pass. This does not add atomic model/capability
negotiation inside the SDK, nor change its session capability snapshot contract.

Only a direct `Unsupported { capability: "images" }` refusal of that attempted
image send receives this evidence. Invalid images and unreadable attachments
keep their existing error shape. Unrelated quota, context, admission and consent
failures keep their existing code, reason and flow. Capability snapshots and
routing pools are not mutated. The existing retry/stream-error paths are unchanged.

This G1 slice has no reliable per-attempt effective routing projection, so it
omits `effective` rather than inventing a pool result or recalculating it. R3
pool constraints and primary/mixed/full coverage are separate work. The diagnostic
contains no provider detail, model identity, path, URL, image data or credential,
and never authorizes an attachment or broadens a permission.

The field defaults to `None` when old events are read and is absent when `None`
is written. The same enriched event follows the existing live/persist/replay
path. The full contract sample includes the object; the minimal sample remains
byte-compatible. The source projection in `docs/api/chat-contract` must be
checked by the real Rust contract generator before publication. Record that
verdict against the exact tested commit in its validation evidence/CI/PR;
the projection and its checksum alone are not runtime certification.

## Validation selections and evidence scope

Use the isolated parent-owned backend runner, SDK96e fakes and the unchanged
Cargo.lock. Do not run these commands against an operator account or start a
second Rust slot. Commands below describe test selection, not execution evidence:

```sh
cargo test --locked --offline --lib chat::manager::image_diagnostic_tests:: -- --test-threads=1
cargo test --locked --offline --lib chat::agent_runtime::image_tests:: -- --test-threads=1
cargo test --locked --offline --lib chat::types::tests::legacy_errors_omit_image_diagnostic_and_still_round_trip -- --exact
cargo test --locked --offline --lib chat::types::tests::image_diagnostic_round_trips_all_six_origins_without_rewriting_positive_evidence -- --exact
cargo test --locked --offline --lib chat::wire_contract:: -- --test-threads=1
```

The manager's 11-test fixture on frozen dd591 produced seven causal
missing-evidence assertions and four green controls. Its strict-Clippy maintenance
form compares `persisted_errors.as_slice()` with `std::slice::from_ref(&error)`
instead of constructing `[error.clone()]`. It borrows the same single expected
JSON value: count, order, equality and diagnostic assertions are unchanged.
The maintenance descendant is therefore **not byte-exact** to the frozen baseline;
this is a borrowing-only test adaptation, not a runtime or diagnostic change.

Every result, including a historical green run, belongs to its exact tested
commit, not to a descendant. Strict formatting and Clippy must pass before the
candidate's new positive fixture/regression run. Positive acceptance requires
all eleven green on that exact commit with its own validation proof; no earlier
test or hook verdict is transferred. New unit tests check legacy
round trips, all six origins (including positive evidence), capture-by-value,
and refusal-cause scoping. Tests overlap in purpose; do not sum overlapping
selections as unique provider capability measurements. Neither fake conformance
nor this wire change proves real image acceptance, SSH, account access, all
routing modes, or total harness parity.
