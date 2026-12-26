# Supervising the server (macOS launchd, Linux systemd)

A supervised server has two failure modes that look identical from the front
door and are not. This page names them, states the contract the binary owes the
supervisor, and gives the three commands that tell them apart.

## The contract: one owner per port, and a duplicate exits 0

The server binds the port **before** any initialization with side effects, so a
duplicate fails immediately instead of connecting to Neo4j, starting watchers and
recovering plan runs it does not own.

That is only half the contract. The other half is the **exit code**:

| Situation | Exit code | Why |
|---|---|---|
| The port is served by a **live orchestrator** (`/api/version` answers with `version` + `build`) | **0** | The supervisor's `KeepAlive { SuccessfulExit = false }` / `Restart=on-failure` relaunches on any *failure* code. Exiting 0 stops the loop by construction; the live instance keeps serving. |
| The port is held by **anything else** (a foreign process, a silent listener) | 1 | A real problem an operator must see. It is not masked. |
| Any other startup failure | 1 | Unchanged. |

The duplicate's message names the version it found and what to do; it is written
to the app log (`tracing`) **and** to the supervisor's redirect.

Why this matters, measured 2026-11-25: a hand-started server held `:8080` while
launchd's job relaunched the duplicate every 5 s — `runs = 590` in one day, 436
`orchestrator starting version` lines in the app log, **zero** errors in that
same log because the error goes to the supervisor's redirect. The mechanism is
`src/single_instance.rs` (probe + typed error) and `src/main.rs` (the exit-code
mapping); the binding site is `src/lib.rs`, search for "Bind the port FIRST".

## The redirect log is trimmed, because launchd never rotates it

`StandardOutPath` / `StandardErrorPath` point at `/tmp/orchestrator.log`. Nothing
rotates that file, and a crash loop writes a full boot per attempt — 1.0 GB in
one night. `ProgramArguments` therefore goes through
`scripts/launchd/po-supervise.sh`, which trims the file (default: keep the last
5 MB, `PO_SUPERVISOR_LOG` / `PO_SUPERVISOR_LOG_KEEP_BYTES` override) and then
`exec`s the server. The trim uses `cat > file`, never `mv`: launchd keeps the
file open in append mode, and a rename would send every later write to an
unlinked inode.

Reference copies of both live in `scripts/launchd/`; the installed files are
`~/Library/LaunchAgents/land.ffs.orchestrator.plist` and the wrapper next to it.

## Diagnostics: three commands

```bash
launchctl print gui/$(id -u)/land.ffs.orchestrator | grep -E "state|runs|last exit code|pid"
lsof -nP -iTCP:8080 -sTCP:LISTEN
ps -o pid,ppid,lstart,etime -p <pid>            # parent 1 = launchd, a shell = hand-started
tail -40 /tmp/orchestrator.log                   # where the real error lives
```

Read them in this order. `runs` climbing every few seconds while `pid` stays
empty means the job cannot start (port taken → verify with `lsof`). A `pid` whose
parent is a shell means the supervised instance is the one that cannot start, and
the shell-owned one is what serves the UI.

## Restarting, correctly

```bash
launchctl kickstart -k gui/$(id -u)/land.ffs.orchestrator
```

Never `./target/release/orchestrator serve` by hand: that instance owns the port
and the supervised one can never take it, which is exactly how the 590-relaunch
loop starts. If a hand-started instance is already running, stop it first.

## Stopping

`SIGTERM` (launchd, systemd, `docker stop`) or Ctrl-C asks the server to stop:

1. Nothing new comes in. Who is being answered is, and each WebSocket is told that the server closes (`1001`). That lasts 5
   seconds at most.
2. The base is closed, when PO holds it itself (Obrain), in 4 seconds at most: its next start has nothing to finish.
3. The process ends by the signal that it was sent. A supervisor sees what it saw before: launchd's `KeepAlive` starts it
   again, systemd takes it for a clean stop.

Asked a second time, it ends at once. What agents were doing is cut: the next start takes it up again.

Killed (`SIGKILL`), or stopped while it starts, it loses nothing either: what was written is on disk, and the next start
finishes what was cut.

## When the disk is full

On Obrain, PO holds its base itself, on a disk that other programs fill too. It keeps 256 MB of it free. Below that:

- What would write is refused: `507`, code `storage_full`, with how much is left. Nothing of it was written.
- What is read still is. `GET /health` answers `200`, `degraded`, and says why in `storage_refuses_writes`.
- Once there is room again, PO writes again. It needs no restart.

Should a write be lost all the same (the disk itself fails), PO no longer knows what it holds. It answers `503`, code
`storage_stopped`, to everything until it is started again; every write that it had acknowledged is there then.

## Backing the base up

On Obrain the base is one folder, `storage.obrain_path`. Stop PO, copy the folder, start PO again. On a Mac, `cp -cR` takes
no time and no room; elsewhere, `cp -R` takes what it takes to copy the files. Never copy it while PO runs: its files change
under the copy.

To go back to it, start PO on the copy: it is a base like any other. The files that people attached are not in it, but in
the folder of the documents (`documents.storage_dir`).
