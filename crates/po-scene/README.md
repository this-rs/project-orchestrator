# po-scene

The 3D scenes of a conversation: what an agent describes in a ```` ```iso-scene ```` block is checked here, laid out, and
told at any moment as forms and their places. It draws nothing and asks for nothing: the screens draw it
(`front/src/ui/scene/gl.rs`), and a test needs no browser.

What an agent is told of it is `SECTION_ISO_SCENE` (`src/chat/prompt_sections.rs`), when the conversation has the 3D scenes on.

## A block

The body is JSON. An unknown field, a wrong name or a number out of its bounds refuses the scene, with all that is to be
corrected at once.

| What | Fields |
|---|---|
| A scene | `title`, `caption` (it in words), `stations` (1 to 12), `layout`, `angles` (a ring only), `home`, `stepSeconds`, `build` (`mode`, `durationMs`), `focal` (0 to 0.25: what is near is bigger) |
| A station | `mech` or `ast`, `tone`, `label` (60 characters), `after` (the numbers of those that it waits for, from 0) |
| One object | `title`, `ast`, `tone`, `label`, `bare` (nothing under it), `parts` (`isolate`, `explode`, `cutaway`) |
| The same work at several moments | `frames` (1 to 24 scenes), `frameMs` |
| A plan as it goes | `{"live": {"plan": "<uuid>"}}`, and nothing else: what is seen comes from the server |

- `layout`: compact, ring, stadium, arch, wings, corners, solo. `build.mode`: parallel, sequential, waves.
- `tone`: green, indigo, amber, red, violet, sky.
- `mech`: the ten machines of `src/machines.rs`. An object of the catalogue is `{"kind": "use", "ref": "…"}`
  (`src/objects.json`).
- The kinds of an `ast`, their fields and their bounds are in `src/tree.rs`: at most 8 levels and 160 forms.
- `v`: the version that it was written for. A later one than this crate knows is refused by its name.

Sculpted objects (`sdf`), which the React screens could draw and which no agent is told of, are refused in those words.

## A live plan

`live::Live` keeps what is shown of a plan: `tell` it the tasks each time that they are read, and it goes by itself from
what it showed to what they say. A work that is under way rises and never ends by itself; one that is done is not done
again; of more than twelve tasks, the most telling are seen and the others are counted.
