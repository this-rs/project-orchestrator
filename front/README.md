# The screens in Leptos

The front end of Project Orchestrator, on the same base as every this-rs application: [Leptos](https://leptos.dev),
compiled to WebAssembly, with the components of `this-ui`. No Node, no npm.

It replaces the React one (`project-orchestrator-frontend`) **screen by screen**. Both are served by the same server: these
live under `/next/`, the React ones everywhere else. They share the session, the language and the menu, whose entries open
the screens where they are.

| Here | Still in React |
|---|---|
| signing in with a password, the list of workspaces, the projects, the objectives, the plans and their tasks, and what a workspace remembers: decisions, notes, proposals, documents | everything else, what runs a plan and draws it, the layers of a project, and the graph of the notes |

## Work on it

```bash
cargo install trunk --locked

cd front                    # rustup installs what rust-toolchain.toml asks for
trunk serve                 # http://127.0.0.1:6601/next/, in front of a server on port 6600
trunk build --release       # into ../dist/next, where the server serves it
cargo test                  # the texts, the dates, the addresses: no browser
```

## What is where

| | |
|---|---|
| `src/nav.rs` | the screens, what they are called, and whether each is here or still in React |
| `src/shell.rs` | what is around every screen: the menu, the path, whether what is shown is live |
| `src/pages/` | the screens |
| `src/ui/` | what they are made of, over `this-ui` |
| `src/api.rs`, `src/session.rs`, `src/live.rs` | the requests, who asks, and the socket that says what changed |
| `src/reading.rs` | something that is read, and read again when it changes |
| `texts/` | every text, in thirteen languages |
| `../crates/po-contract` | the types of what the server answers, compiled into both |
| `../crates/po-scene` | the 3D scenes that an agent describes: read, laid out, and told at any moment to `src/ui/scene/` |

## Move a screen

1. Its types go from the server to `crates/po-contract`; the server keeps its path to them with `pub use`. The part of a
   large answer that a screen reads has its own type there (`ProjectSeen`).
2. Its page goes in `src/pages/`, its route in `src/app.rs`, and its concept says yes in `Concept::is_here`
   (`src/nav.rs`): the menu and every link lead to it from then on.
3. Its texts go in `texts/*.json`. `tr!("…")` does not compile with a name that is not in `en.json`; the tests refuse a
   language that lacks one, and a text that no screen says.
4. `src/api/front_contract_tests.rs` asks the server for what it reads.

## What it weighs

One file for all the screens, kept by the browser until it changes. Compressed: 600 KB of base, then about 50 KB for a kind
of thing (its list and its page). CI writes what each build weighs in its summary.

## Rules

- What the server sends is read with `po-contract`, never with a type that is declared here.
- Something that is read says what makes it change (`Live::follow`), and is read again by itself.
- What is already on the screen stays there while it is read again, or when the network is away.
- What every this-rs application could use goes to `this-ui`; what only Project Orchestrator shows stays here.
