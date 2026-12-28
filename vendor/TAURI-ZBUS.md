# Temporary Tauri D-Bus patches

The published Tauri plugins below require zbus 5. Their shared dependency
must move to zbus 6.9.0 or a compatible later release to address
[RUSTSEC-2026-0724](https://rustsec.org/advisories/RUSTSEC-2026-0724.html).
Cargo resolves both local copies through the root `[patch.crates-io]`.
They retain their published package versions and the original MIT and
Apache-2.0 licenses. No audit exceptions are required.

## Provenance

Both archives are from crates.io. The SHA-256 values match the registry
entries in the workspace lockfile before the patches.

| Package | Archive SHA-256 |
| --- | --- |
| [tauri-plugin-opener 2.7.3](https://static.crates.io/crates/tauri-plugin-opener/tauri-plugin-opener-2.7.3.crate) | `54592c6718b42ab198bf11bda6a428a3553ca2f2f8e506df56f6a063ec328331` |
| [tauri-plugin-single-instance 2.5.5](https://static.crates.io/crates/tauri-plugin-single-instance/tauri-plugin-single-instance-2.5.5.crate) | `726b6da0dd5bd1344f84f4108a622c07d01923baacb5c803a605189672c5352f` |

Compare against each extracted archive after omitting `Cargo.lock`,
`Cargo.toml.orig`, `.cargo_vcs_info.json` and `CHANGELOG.md`. Changes
are limited to the two normalized Cargo manifests and these Rust files.

- Opener's `src/reveal_item_in_dir.rs` uses async FileManager1 and portal
  proxies on Linux and BSD. The public API remains synchronous.
- Single-instance's `src/platform_impl/linux.rs` uses the async connection
  builder, validates application identifiers before connecting, forwards
  arguments and releases the bus name on teardown. Tauri polls setup
  and teardown on a separate thread. A synchronous caller on a Tokio
  worker lets another worker continue before it waits.
- Single-instance's `tests/dbus_errors.rs` sets up the rejecting receiver
  with the async builder. The existing assertions are unchanged.

With [zbus `default-rt`](https://docs.rs/zbus/latest/zbus/runtime/index.html),
a future polled by another executor uses the process-wide runtime from
[zruntime's `helper` feature](https://docs.rs/zruntime/latest/zruntime/#per-thread-runtimes).
Its helper thread keeps the single-instance service responsive between
calls. Tauri retains the connection in its resource table until teardown.
The opener uses `zruntime::block_on` for the duration of a reveal request.

See [Tauri's tracking issue](https://github.com/tauri-apps/plugins-workspace/issues/3716)
and [the upstream single-instance proposal](https://github.com/tauri-apps/plugins-workspace/pull/3759)
for the API migration. No fork or branch is required to build.

## Linux checks

Use the repository's desktop CI prerequisites, including the frontend
assets and MCP executable. Check the actual workspace lockfile first.

```sh
cargo tree --locked -p project-orchestrator-desktop -i zbus
cargo audit
cargo test --locked -p project-orchestrator-desktop
```

The excluded plugin's upstream integration tests run separately with
their own development dependencies and a real private D-Bus session.

```sh
dbus-run-session -- cargo test \
  --manifest-path vendor/tauri-plugin-single-instance/Cargo.toml \
  --test dbus_errors --test instance_lock -- --ignored --test-threads=1
```

## Removal

Once both plugins have compatible published releases, update the desktop
requirements, remove both patch and workspace exclusion entries, delete
the vendored plugin directories and this note, then refresh Cargo.lock.
Repeat the Linux checks and confirm that the workspace has no zbus 5
entry. Keep the independent neo4rs patch.
