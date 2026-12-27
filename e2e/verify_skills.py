#!/usr/bin/env python3
"""Check an isolated skills artifact, including restart modes and exact UI writes."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
from uuid import UUID

from verify_forms import PHASES, SLUGS, require, revisions


CLIENTS = ("react", "leptos")
BASE = "/api/skills"


def oracle(phase, projects, ids, packages, with_import):
    """Use only the dynamic identifiers and export digests, never saved form fields."""
    n = 4 if phase != "write" and with_import else 2
    identities = ids if n == 4 else [dict(id=entry["id"]) for entry in ids[:2]]
    report = dict(phase=phase, checked_skills=n, ids=identities, with_import=with_import,
                  projects=projects, writes=[], invalid=[], reads=[], dom=[], fixtures=[])

    def form(i):
        owner = CLIENTS[i % 2]
        return dict(project_id=projects[i]["id"], name="Review " + owner,
                    description="Check changes for " + owner, tags=["review", owner])

    def skill(i, stage):
        status = "imported" if i >= 2 else ("emerging" if stage == "created" else "active")
        return dict(form(i), id=ids[i]["id"], status=status, trigger_patterns=[])

    def note(i):
        return dict(project_id=projects[i]["id"], content=f"Check the tests for {CLIENTS[i % 2]}.",
                    note_type="tip", importance="medium", id=ids[i]["note"],
                    tags=["member"] if i < 2 else ["member", "imported"])

    def snapshot(stage):
        size = 0 if stage == "empty" else (4 if stage == "imported" else 2)
        details = [skill(i, stage) for i in range(size)]
        members = [[note(i)] if size == 4 else [] for i in range(size)]
        lists = [[ids[i]["id"]] if i < size else [] for i in range(4)]
        report["reads"].append(dict(stage=stage, details=details, members=members, lists=lists))
        if size:
            for client in CLIENTS:
                rows = [dict(name=s["name"], description=s["description"],
                             project=projects[i]["name"], status=s["status"].capitalize())
                        for i, s in enumerate(details)]
                report["dom"].append(dict(stage=stage, client=client, rows=rows))

    def submit(client, number, path, body, ack):
        report["writes"].append(dict(
            number=number, client=client, path=path, method="PUT" if number == 81 else "POST",
            status=200 if number == 81 else 201, body=body, ack=ack,
        ))

    if phase == "write":
        snapshot("empty")
        for i, client in enumerate(CLIENTS):
            report["invalid"].append(dict(number=80, client=client, reason="Name is required"))
            submit(client, 80, BASE, form(i), skill(i, "created"))
        snapshot("created")
    elif phase == "read-and-clear":
        snapshot("created")
        for i, editor in enumerate(reversed(CLIENTS)):
            path = BASE + "/" + ids[i]["id"]
            report["invalid"].append(dict(number=81, probe=path, status=400,
                                          before=skill(i, "created")))
            submit(editor, 81, path, dict(status="active"), skill(i, "active"))
        snapshot("active")
        if with_import:
            for i, importer in enumerate(reversed(CLIENTS)):
                source = projects[i]["slug"]
                path = f"{BASE}/{ids[i]['id']}/export?source_project_name={source}"
                report["fixtures"].append(dict(path=path, member=note(i), signed=True,
                                               package=packages[i]))
                report["invalid"].append(dict(number=82, client=importer,
                                              reason="Choose a skill package (.json) first"))
                body = dict(project_id=projects[i + 2]["id"], package=packages[i],
                            conflict_strategy="skip")
                ack = dict(skill_id=ids[i + 2]["id"], notes_created=1, decisions_imported=0,
                           was_merged=False, source_project=source)
                submit(importer, 82, BASE + "/import", body, ack)
            snapshot("imported")
    elif phase == "read-deleted":
        snapshot("imported" if with_import else "active")
    else:
        raise ValueError("unrecognized skills phase")
    return report


def verify(data, with_import, react_sha, po_sha):
    revisions(data, react_sha, po_sha)
    require(data["backend"] == "obrain" and data["skipped"] == [], "wrong backend or omitted runs")
    require([r["mode"] for r in data["runs"]] == ["term", "kill"], "restart modes")
    identities, exports = set(), set()
    for run in data["runs"]:
        servers = run["servers"]
        require([s["create"] for s in servers] == [True, False, False], "base recreated")
        require(len({s["pid"] for s in servers}) == 3, "missing process boundary")
        for i, server in enumerate(servers):
            expected = (-9,) if i < 2 and run["mode"] == "kill" else (0, -15)
            require(server["exit"] in expected, "wrong exit mode")
        phases = run["phases"]
        require([p["phase"] for p in phases] == list(PHASES), "missing skill phase")
        first, middle, last = phases
        projects = first["projects"]
        require(len(projects) == 4, "incomplete four-project fixture")
        for p, slug in zip(projects, SLUGS):
            require(p == dict(id=p["id"], name="Form " + slug, slug=slug), "wrong project")
        ids = middle["ids"]
        require(len(ids) == (4 if with_import else 2), "skill count")
        for entry in ids:
            require(set(entry) == ({"id", "note"} if with_import else {"id"}), "wrong ID keys")
        for uid in [p["id"] for p in projects] + [v for entry in ids for v in entry.values()]:
            require(isinstance(uid, str) and str(UUID(uid)) == uid and UUID(uid).int != 0,
                    "invalid entity ID")
            require(uid not in identities, "duplicate entity or retained ID across modes")
            identities.add(uid)
        fixtures = middle["fixtures"]
        require(len(fixtures) == (2 if with_import else 0), "wrong number of exports")
        packages = [entry["package"] for entry in fixtures]
        for digest in packages:
            require(re.fullmatch(r"[a-f0-9]{64}", digest) and digest not in exports,
                    "missing or reused digest")
            exports.add(digest)
        for phase in phases:
            require(re.fullmatch(r"\d+(?:\.\d+){2,3}", phase.get("chromium", "")),
                    "missing Chromium version")
            wanted = oracle(phase["phase"], projects, ids, packages, with_import)
            require(set(phase) == set(wanted) | {"chromium"}, "incomplete skill proof")
            for key, value in wanted.items():
                require(json.dumps(phase[key], sort_keys=True) == json.dumps(value, sort_keys=True),
                        f"{run['mode']}/{phase['phase']}: invalid {key}")
    return dict(backend="obrain", browser_operations=[80, 81, 82] if with_import else [80, 81],
                modes=["term", "kill"], po_sha=po_sha, react_sha=react_sha)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--with-import", action="store_true", help="require both signed skill imports")
    parser.add_argument("--react-sha", required=True)
    parser.add_argument("--po-sha", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.artifact.read_text()), args.with_import,
                            args.react_sha, args.po_sha), indent=2))
