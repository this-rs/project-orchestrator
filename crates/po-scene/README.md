# po-scene

The 3D scenes of a conversation: what an agent describes in a ```` ```iso-scene ```` block is checked here, laid out, and
told at any moment as forms and their places. It draws nothing and asks for nothing: the screens draw it
(`front/src/ui/scene/gl.rs`), and a test needs no browser.

What an agent is told of it is `SECTION_SCENES` (`src/chat/prompt_sections.rs`), where the screens are those in Leptos; its
examples are read by this crate in a test. Where the React ones are served, it is `SECTION_ISO_SCENE`, which has no
`structure` and no live plan.

## A block

The body is JSON. An unknown field, a wrong name or a number out of its bounds refuses the scene, with all that is to be
corrected at once.

| What | Fields |
|---|---|
| A scene | `title`, `caption` (it in words), `stations` (1 to 12), `layout`, `angles` (a ring only), `home`, `stepSeconds`, `build` (`mode`, `durationMs`), `focal` (0 to 0.25: what is near is bigger) |
| A station | `mech` or `ast`, `tone`, `label` (60 characters), `after` (the numbers of those that it waits for, from 0) |
| One object | `title`, `ast`, `tone`, `label`, `bare` (nothing under it), `parts` (`isolate`, `explode`, `cutaway`) |
| The same work at several moments | `frames` (1 to 24 scenes), `frameMs` |
| What something is made of | `title`, `caption`, `structure` (below) |
| A plan as it goes | `{"live": {"plan": "<uuid>"}}`, and nothing else: what is seen comes from the server |

- `layout`: compact, ring, stadium, arch, wings, corners, solo. `build.mode`: parallel, sequential, waves.
- `tone`: green, indigo, amber, red, violet, sky.
- `mech`: the ten machines of `src/machines.rs`. An object of the catalogue is `{"kind": "use", "ref": "…"}`
  (`src/objects.json`).
- The kinds of an `ast`, their fields and their bounds are in `src/tree.rs`: at most 8 levels and 160 forms.
- `v`: the version that it was written for. A later one than this crate knows is refused by its name.

Sculpted objects (`sdf`), which the React screens could draw and which no agent is told of, are refused in those words.

## A structure

What decides of the picture is what the thing is, and not a decor: its parts (`things`), what holds what (`in`), what goes to
what (`links`) and how much there is of each (`size`, `height`, `heat`).

```json
{"title": "src/ by size and churn", "structure": {
  "measures": {"size": "lines", "height": "commits in 90 days"},
  "things": [{"id": "chat"}, {"id": "manager", "label": "manager.rs", "in": "chat", "size": 15120, "height": 82}],
  "links": []}}
```

| What | Fields |
|---|---|
| `things` (1 to 400) | `id`, `label` (60 characters), `in` (6 deep), `size`, `height`, `heat`, `tone`, `text` (240 characters: said when it is chosen) |
| `links` (at most 600) | `from`, `to`, `weight`, `flow` (something is seen going there) |
| `measures` | of what `size`, `height`, `heat` and `weight` are. One that is used and not said is refused: a picture of numbers that nobody named only looks as if it said something |
| `as` | `city`, `layers`, `web`; when it is not said, what is given decides: a height, or sizes in what holds them, make a city |
| `chosen` | the `id` of what is lit first, with its links |
| `code` | instead of `things`: `{"project": "<slug>", "folder": "src/chat"}`. The server says what it is made of (`GET /api/projects/{slug}/code/map`), and one goes from a folder to those that it holds. `chosen` is a path |

- `city`: what holds others is the ground under them, a size is an area, a height is a height. More than 40 links are only
  seen for what one chooses; and when what one chooses has more than 24, they go to folders, and not to each of their files.
- `layers`: what comes from others is on a sheet after them. Refused when the links go round.
- `web`: what is linked is near. The same is always laid out the same way.
- A colour is a `heat` (one hue, from dark to light), or a `tone`, or the group that it is of: six colours for the biggest
  groups, then grey. When almost all is in one of them, the groups are what that one holds.

A screen that has the data makes a `structure::Given`, and `made()` lays it out: `read` does the same from a block.

`Structure::notes` gives the names that there is room for, `under` what is at a place of the picture, `about` what is known
of a thing, and `moves` whether the next picture is another one: one that is built and in which nothing goes is not drawn
again.

## A live plan

`live::Live` keeps what is shown of a plan: `tell` it the tasks each time that they are read, and it goes by itself from
what it showed to what they say. A work that is under way rises and never ends by itself; one that is done is not done
again; of more than twelve tasks, the most telling are seen and the others are counted.
