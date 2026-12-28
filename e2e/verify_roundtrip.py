"""Audit the archived migration records independently of the server process."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
from uuid import UUID


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(value):
    require(isinstance(value, str), "missing fixture UUID")
    parsed = UUID(value)
    require(str(parsed) == value and parsed.int != 0, "bad fixture UUID")
    return value


def check_reopen(screen, legacy, deleted, targets):
    """Cross-check browser observations with the independent migration and loss reports."""
    ordered = screen["ordered"]
    require(len(ordered) == len(set(map(identity, ordered))) == legacy["notes"], "wrong rendered note set")
    require(screen["deleted"] == deleted and set(ordered).isdisjoint(deleted), "resurrected note")
    require(targets <= set(ordered), "lost profile target on screen")
    prefix = "/next/workspace/upgrade/"
    paths = screen["visited"]
    fixed = {"/next/", prefix + "overview", prefix + "tasks/" + legacy["task"], prefix + "notes"}
    project = prefix + "projects/fixture/intelligence"
    fixed.update((project, project + "/graph", project + "/vector-space"))
    require(len(paths) == len(set(paths)) and fixed <= set(paths), "wrong or repeated bookmark")
    details = {p.removeprefix(prefix + "notes/") for p in paths if p.startswith(prefix + "notes/")}
    plans = [p.removeprefix(prefix + "plans/") for p in paths if p.startswith(prefix + "plans/")]
    require(len(plans) == 1, "wrong plan bookmark")
    identity(plans[0])
    require(len(details) == 3 and targets <= details <= set(ordered), "wrong note bookmarks")
    require(len(paths) == len(fixed) + len(details) + len(plans), "unexpected bookmark")
    graph = screen["graph"]
    require(graph["nodes"] >= len(ordered) + 2 and graph["edges"] >= graph["links"] >= len(ordered),
            "incomplete graph projection")


def audit(records, version, *, require_identity=True):
    """Equality is required within a phase and a change across each write barrier."""
    phases, indexes = {}, {}
    sequence = []
    for row in records:
        if row["phase"] in ("upgraded-profile", "search-index") or "verified_sha256" in row:
            require(row["version"] == version, "unrelated release")
        index = row["phase"] == "search-index"
        group = indexes if index else phases
        key = row["stage"] if index else row["phase"]
        require(key not in group, f"duplicate {key}")
        group[key] = row
        sequence.append(("index/" if index else "") + key)
    expected = [
        "legacy", "index/legacy", "interrupted-copy", "unfinished", "fallback", "index/fallback",
        ".po-migration-done", "upgrade", "obrain-writes", "reopen", "upgraded-profile",
        "after-profile-loss", "leptos-reopen", "stale-source", ".po-returned", "return",
        "index/return", "reopen-return", "index/reopen-return", "wrong-neo4j", "wrong-meili",
        "returned-base", "legacy-return", "index/legacy-return",
    ]
    require(sequence == expected, "missing or reordered migration steps")
    interrupted = phases["interrupted-copy"]
    require(interrupted["signal"] == "SIGKILL" and interrupted["staged_bytes"] > 0, "no interrupted copy")
    for step, reason in {"unfinished": "stopped before it was whole", "stale-source": "storage rollback refused",
                         "wrong-neo4j": "storage way back refused", "wrong-meili": "storage way back refused",
                         "returned-base": "storage backend refused"}.items():
        require(phases[step]["refusal"] == reason, f"wrong refusal at {step}")
    legacy = phases["legacy"]
    identities = {key: identity(legacy[key]) for key in ("project", "task", "decision")}
    require(len(set(identities.values())) == 3, "aliased graph identities")
    observed = []
    for stages in (
        ["legacy", "fallback", "upgrade"], ["obrain-writes", "reopen"],
        ["after-profile-loss", "return", "reopen-return", "legacy-return"],
    ):
        fingerprints = set()
        for stage in stages:
            row = phases[stage]
            require(row["notes"] == 27 and row["anchors"] == (55 if not observed else 56), stage)
            require(all(row[key] == value for key, value in identities.items()), f"changed identity at {stage}")
            require(len(row["removed"]) == len(set(map(identity, row["removed"]))) == (1 if not observed else 2),
                    f"deletions at {stage}")
            require(row["removed"] == phases[stages[0]]["removed"], f"changed deletions at {stage}")
            require(re.fullmatch("[0-9a-f]{64}", row["verified_sha256"]), f"bad digest at {stage}")
            fingerprints.add(row["verified_sha256"])
        require(len(fingerprints) == 1, f"manifest disagreement across {stages}")
        observed.append(fingerprints.pop())
    require(len(set(observed)) == 3, "writes did not change both successive manifests")
    deleted = phases["obrain-writes"]["removed"]
    require(set(deleted) > set(phases["legacy"]["removed"]), "lost original deletion")
    require(deleted == phases["legacy-return"]["removed"], "return changed deleted identities")
    for step, stage in ((".po-migration-done", "upgrade"), (".po-returned", "return")):
        marker = phases[step]
        require(marker["nodes"]["Note"] == phases[stage]["notes"], f"wrong note count at {step}")
        require(marker["relationships"]["LINKED_TO"] == phases[stage]["anchors"],
                f"wrong link count at {step}")
    roots = set()
    for stages in (["legacy", "fallback"], ["return", "reopen-return", "legacy-return"]):
        digests = set()
        for stage in stages:
            row = indexes[stage]
            require(row["documents"] == phases[stage]["notes"], f"indexed count at {stage}")
            require(row["absent"] == len(phases[stage]["removed"]), f"stale index at {stage}")
            require(re.fullmatch("[0-9a-f]{64}", row["observed_sha256"]), f"index digest at {stage}")
            digests.add(row["observed_sha256"])
        require(len(digests) == 1, f"raw index disagreement across {stages}")
        roots.update(digests)
    require(len(roots) == 2, "stale index on return")
    profile = phases["upgraded-profile"]
    if require_identity or "same_root_account" in profile:
        require(profile.get("same_root_account") is True, "profile identity changed or missing")
    require(profile["task"] == phases["legacy"]["task"], "wrong profile task")
    rounds = profile["rounds"]
    require(len(rounds) == 3 and profile["dropped"] == 6, "incomplete loss series")
    last = 0
    for wave in rounds:
        require(wave["dropped"] == 2 and len(wave["ids"]) == len(set(wave["ids"])) == 2, "wrong lost writes")
        require(set(wave["ids"]) == set(rounds[0]["ids"]), "wrong profile targets")
        require(set(wave["ids"]).isdisjoint(deleted), "deleted target")
        require(wave["sequence"] == wave["checkpoint"] and int(wave["sequence"]) > last, "old checkpoint")
        last = int(wave["sequence"])
    require(profile["sequence"] == profile["checkpoint"] == rounds[-1]["sequence"], "stale final checkpoint")
    check_reopen(phases["leptos-reopen"], legacy, deleted, set(rounds[0]["ids"]))
    return dict(version=version, manifests=observed, indexed_reads=len(indexes),
                same_root_account=profile.get("same_root_account"),
                rounds=len(rounds), returned_notes=phases["legacy-return"]["notes"],
                deleted=len(deleted), anchors=phases["legacy-return"]["anchors"])


def check_negative_controls(records, version, *, require_identity=True):
    """Corrupt one detail at a time in memory using this job's own reports."""
    def at(data, phase, stage=None):
        return next(r for r in data if r["phase"] == phase and r.get("stage") == stage)

    cases = {
        "swapped project": lambda d: at(d, "return").update(project=d[0]["task"]),
        "swapped decision": lambda d: at(d, "reopen").update(decision=d[0]["project"]),
        "lost link on return": lambda d: at(d, ".po-returned")["relationships"].update(LINKED_TO=55),
        "wrong source count": lambda d: at(d, ".po-migration-done")["nodes"].update(Note=26),
        "unrelated refusal": lambda d: at(d, "wrong-meili").update(refusal="timeout"),
        "missing graph": lambda d: at(d, "leptos-reopen")["graph"].update(links=0),
        "other task bookmark": lambda d: at(d, "leptos-reopen")["visited"].__setitem__(
            3, "/next/workspace/upgrade/tasks/" + d[0]["project"]),
        "duplicate rendered note": lambda d: at(d, "leptos-reopen")["ordered"].__setitem__(
            0, at(d, "leptos-reopen")["ordered"][1]),
        "resurrection": lambda d: at(d, "leptos-reopen")["ordered"].__setitem__(-1, d[0]["removed"][0]),
        "wrong lost count": lambda d: at(d, "upgraded-profile").update(dropped=5),
        "extra target": lambda d: at(d, "upgraded-profile")["rounds"][0]["ids"].append(
            at(d, "upgraded-profile")["rounds"][0]["ids"][0]),
        "truncation": lambda d: d.pop(),
        "foreign version": lambda d: d[0].update(version="v0.0.0"),
        "duplicate phase": lambda d: d.append(d[-1]),
        "stale rollback": lambda d: at(d, "return").update(verified_sha256=d[0]["verified_sha256"]),
        "stale index": lambda d: at(d, "search-index", "return").update(
            observed_sha256=at(d, "search-index", "legacy")["observed_sha256"]),
        "lost deletion": lambda d: at(d, "legacy-return")["removed"].pop(),
        "repeated checkpoint": lambda d: at(d, "upgraded-profile")["rounds"].__setitem__(
            1, at(d, "upgraded-profile")["rounds"][0]),
        "only one lost write": lambda d: at(d, "upgraded-profile")["rounds"][2].update(dropped=1),
        "repeated target": lambda d: at(d, "upgraded-profile")["rounds"][0].update(ids=["same", "same"]),
    }
    if require_identity:
        cases["different account"] = lambda d: at(d, "upgraded-profile").update(same_root_account=False)
        cases["missing account"] = lambda d: at(d, "upgraded-profile").pop("same_root_account")
    for name, corrupt in cases.items():
        mutated = deepcopy(records)
        corrupt(mutated)
        try:
            audit(mutated, version, require_identity=require_identity)
        except ValueError:
            continue
        raise AssertionError(f"false positive for {name}")
    return len(cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--pre-identity", action="store_true", help="accept reports predating the account check")
    args = parser.parse_args()
    folder = args.directory
    for release, name in (("v0.0.20", "upgrade-v20.jsonl"), ("v0.0.21", "upgrade.jsonl")):
        data = (folder / name).read_text().splitlines()
        rows = [json.loads(line) for line in data]
        summary = audit(rows, release, require_identity=not args.pre_identity)
        summary["rejected_controls"] = check_negative_controls(rows, release, require_identity=not args.pre_identity)
        print(json.dumps(summary))
