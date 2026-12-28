#!/usr/bin/env python3
"""Check an actual forms.json artifact. No API calls, credentials or inferred runs."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import re


REACT_SHA = "ee93ee0b7d8ca6f81d22524ef2f1634a8782695b"
PO_SHA = "e8e96b1681d2e560bf808feb7b090192440b7539"
CLIENTS = ("react", "leptos")
PHASES = ("write", "read-and-clear", "read-deleted")
SLUGS = ("this", "this-harness", "obrain", "llama-obrain")
CREATES = [25, 40, 52, 84, 86]
EDITS = [24, 26, 41, 42, 53, 53, 83, 85]
FORM = {54: "src/services/plans.ts:65", 55: "src/services/plans.ts:77"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def verify_extra_dom(phase):
    """Reconstruct both clients' detail pages from independent API snapshots."""
    expected = []
    for row in phase["additionalReads"]:
        plan, task, decision = row["linked"], row["task"], row["decision"]
        pages = [
            ("/plans/" + plan["id"], plan["title"], []),
            ("/tasks/" + task["id"], task["title"],
             [row["step"]["description"], decision["description"]]),
            ("/decisions/" + decision["id"], decision["description"],
             [row["link"]["impact_description"]]),
        ]
        pages.extend(("/notes/" + note["id"], note["content"], []) for note in row["notes"])
        for client in CLIENTS:
            expected.extend(dict(client=client, path=path, title=title, details=details)
                            for path, title, details in pages)
    observed = [item for item in phase["dom"] if "path" in item]
    require(observed == expected, "missing or incorrect cross-client page observations")


def verify_extra(first, middle, last):
    for phase, cases in zip((first, middle, last), (CREATES, EDITS, [])):
        actual = Counter((item["client"], item["number"]) for item in phase["additional"])
        required = Counter((client, case) for client in CLIENTS for case in cases)
        require(actual == required, "missing or repeated extra operations")
    require(first["transient"] == [], "unexpected tracker state")
    for client in CLIENTS:
        submissions = [item for item in middle["transient"] if item["client"] == client]
        after = [item for item in last["transient"] if item["client"] == client]
        require(len(submissions) == len(after) == 1, "incomplete feedback proof")
        submitted = submissions[0]
        record = submitted["immediate"]
        require(submitted["number"] == 34 and submitted["rejected"] == 400
                and submitted["before"] == [], "feedback validation")
        completion = submitted["completion"]
        require(completion["target_type"] == "task" and completion["target_id"] == record["target_id"]
                and completion["project_id"] == record["project_id"]
                and completion["score"] == 1 and completion["id"] != record["id"],
                "completion and explicit feedback must be distinct")
        require(record["project_id"] != submitted["plan_default"]
                and record["target_type"] == "task"
                and record["score"] == (1 if client == "react" else -1), "wrong feedback target")
        require(after[0]["target_id"] == record["target_id"] and after[0]["reopened"] == [],
                "feedback lifetime changed")
    new, edit, reopened = (phase["additionalReads"] for phase in (first, middle, last))
    require((len(new), len(edit), len(reopened)) == (2, 4, 2), "missing cross-reads")
    require(new == edit[:2] and edit[2:] == reopened, "extra state changed on restart")
    for phase in (first, middle, last):
        verify_extra_dom(phase)
    for phase, rows in ((first, new), (last, reopened)):
        require([row["task"] for row in rows] == phase["plan"]["tasks"][:2],
                "cross-reads refer to different tasks")
    for before, after in zip(new, reopened):
        for key in ("linked", "step", "decision"):
            require(before[key]["id"] == after[key]["id"], "changed identity for " + key)
        require(len(before["linked"]["members"]) == 1, "initial membership")
        require(len(set(after["linked"]["members"])) == 2, "edited memberships")
        require(before["linked"]["project_id"] in after["linked"]["members"], "lost project")
        require(after["linked"]["project_id"] in after["linked"]["members"], "broken default")
        require(before["task"]["tags"] and after["task"]["tags"] == [], "task tags not cleared")
        require(before["step"]["verification"] and after["step"]["verification"] is None,
                "step verification not cleared")
        require(before["decision"]["chosen_option"] and after["decision"]["chosen_option"] is None,
                "decision choice not cleared")
        require(before["link"] == after["link"] and after["link"]["entity_type"] == "File",
                "lost AFFECTS relation")
        require(len(before["notes"]) == 1 and len(after["notes"]) == 2, "wrong note count")
        old, successor = after["notes"]
        require(old["tags"] == [] and old["id"] == before["notes"][0]["id"], "note update")
        require(old["superseded_by"] == successor["id"] and successor["supersedes"] == old["id"],
                "missing note link")
        doc = before["document"]
        require(doc["listed"] and doc["raw"] == doc["metadata"] == 200, "missing original")
        require(after["document"] == dict(doc, listed=False, metadata=404, raw=404), "visible after DELETE")


def verify_initial(phase):
    """Check observable wire data and successive reads against independent literal values."""
    plan = phase["plan"]
    path = "/api/plans/" + plan["id"] + "/"
    previous = {"tasks": [], "constraints": []}
    sort = lambda rows: sorted(rows, key=lambda row: row["id"])
    require(len(phase["forms"]) == 6, "incomplete input history")
    for i, form in enumerate(phase["forms"]):
        client = CLIENTS[i % 2]
        if i < 4:
            kind, number = "tasks", 54
            expected = dict(title="Update " + SLUGS[i], description="Changes for " + SLUGS[i],
                            tags=["global", "tag" + str(i)], priority=i + 1, estimated_complexity=10 - i)
        else:
            kind, number = "constraints", 55
            expected = dict(constraint_type="testing", description="Verify " + client, enforced_by="CI " + client)
        key = plan[kind][len(previous[kind])]["id"]
        saved = dict(expected, id=key)
        require(plan[kind][len(previous[kind])] == saved, "object differs from expected submission")
        wire = expected.copy()
        if client == "leptos" and number == 54:
            wire.update(dict.fromkeys(["acceptance_criteria", "affected_files", "depends_on", "steps",
                                       "due_date", "estimated_minutes"]))
        require(phase["writes"][i] == dict(client=client, method="POST", path=path + kind,
                                          body=wire, status=200), "unexpected HTTP contract")
        require(form == dict(client=client, operation=FORM[number], validation="empty description blocked locally",
                             before=sort(previous[kind]), response=saved,
                             immediate=sort(previous[kind] + [saved])), "invalid before/response/read sequence")
        previous[kind].append(saved)
    require(phase["rejected"] == [dict(method="POST", path=path + "constraints", status=422)] + [
        dict(method="PUT", path="/api/tasks/" + t["id"] + "/execution-project", status=400)
        for t in plan["tasks"]], "wrong negative control")


def revisions(data, react_sha=REACT_SHA, po_sha=PO_SHA):
    for key, wanted in (("react_sha", react_sha), ("po_sha", po_sha)):
        require(re.fullmatch(r"[a-f0-9]{40}", wanted or ""), "invalid expected commit " + key)
        require(data.get(key) == wanted, "wrong or missing commit " + key)


def expected_tasks(initial, phase_index, core_only):
    """Only #83 edits the first two tasks. Reconstruct the expected edits independently."""
    if not phase_index or core_only:
        return initial
    return [dict(task, title=task["title"] + " edited",
                 description="Verify the assigned project", priority=8,
                 estimated_complexity=6, tags=[]) if index < 2 else task
            for index, task in enumerate(initial)]


def verify_later_rejections(middle, last, core_only):
    # A claim inside a transient result is no substitute for the HTTP log.
    invalid = dict(method="POST", path="/api/feedback", status=400)
    expected = [] if core_only else [invalid, invalid]
    require(middle.get("rejected") == expected, "missing or unexpected feedback refusal")
    require(last.get("rejected") == [], "unexpected rejected write during final read")


def verify(data, core_only=False, react_sha=REACT_SHA, po_sha=PO_SHA):
    require(data["backend"] == "obrain" and data["skipped"] == [], "wrong backend or skipped cases")
    revisions(data, react_sha, po_sha)
    require([run["mode"] for run in data["runs"]] == ["term", "kill"], "need SIGTERM and SIGKILL")
    plans = set()
    for run in data["runs"]:
        servers = run["servers"]
        require([srv["create"] for srv in servers] == [True, False, False], "base recreated")
        require(len({srv["pid"] for srv in servers}) == 3, "missing process boundary")
        for i, server in enumerate(servers):
            expected = (-9,) if i < 2 and run["mode"] == "kill" else (0, -15)
            require(server["exit"] in expected, "wrong exit mode")
        require([s["phase"] for s in run["phases"]] == list(PHASES), "missing phase")
        first, middle, last = run["phases"]
        verify_initial(first)
        verify_later_rejections(middle, last, core_only)
        plan = first["plan"]
        plans.add(plan["id"])
        require([p["slug"] for p in plan["projects"]] == list(SLUGS), "project identities")
        tasks = [t["id"] for t in plan["tasks"]]
        ids = [p["id"] for p in plan["projects"]]
        require(len(set(tasks)) == len(set(ids)) == 4, "incomplete task or project set")
        require(len(plan["constraints"]) == 2, "missing constraint")
        require(all(c["enforced_by"] and "severity" not in c for c in plan["constraints"]),
                "invalid constraint shape")
        want = Counter((client, FORM[n]) for client in CLIENTS for n in (54, 54, 55))
        got = Counter((f["client"], f["operation"]) for f in first["forms"])
        require(got == want, "missing task or constraint form")
        rejected = Counter(req["status"] for req in first["rejected"])
        require(rejected == Counter({400: 4, 422: 1}), "missing negative checks")
        counts = (10, 4, 0) if core_only else (20, 24, 0)
        for i, phase in enumerate(run["phases"]):
            current = phase["plan"]
            require(phase["checked_tasks"] == 4 and phase["chromium"], "missing browser proof")
            require(current["tasks"] == expected_tasks(plan["tasks"], i, core_only),
                    "unexpected task changes or lost task edits")
            require(current["id"] == plan["id"] and current["projects"] == plan["projects"],
                    "identity changed")
            require([t["id"] for t in current["tasks"]] == tasks, "tasks changed")
            require(current["constraints"] == plan["constraints"], "constraints changed")
            for client in CLIENTS:
                for constraint in plan["constraints"]:
                    require(dict(client=client, constraint=constraint["id"],
                                 enforced_by=constraint["enforced_by"]) in phase["dom"],
                            "constraint missing from the rendered page")
            require(len(phase["writes"]) == counts[i], "incomplete mutation capture")
            require(all(w["status"] in (200, 201, 204) for w in phase["writes"]), "failed submission")
            for j, task in enumerate(tasks):
                expected = ids[j] if i < 2 else None
                effective = ids[j] if i < 2 else ids[-1]
                require(any(r == {"task": task, "explicit": expected, "effective": effective}
                            for r in phase["reads"]), "no matching task read")
                for client in CLIENTS:
                    name = plan["projects"][j if i < 2 else -1]["name"]
                    require(any(r == {"task": task, "client": client, "explicit": expected, "name": name}
                                for r in phase["dom"]), "client did not display the effective project")
                if i < 2:
                    path = "/api/tasks/" + task + "/execution-project"
                    matches = [w for w in phase["writes"] if w["path"] == path]
                    require(matches == [{"path": path, "client": CLIENTS[(i + j) % 2],
                                         "method": "PUT" if i == 0 else "DELETE", "status": 204,
                                         "body": {"project_id": ids[j]} if i == 0 else None}],
                            "assignment and clearing must use opposite clients")
        require(middle["plan"] == last["plan"], "last acknowledged state did not survive")
        if not core_only:
            verify_extra(first, middle, last)
    require(len(plans) == 2, "the crash and termination runs were not independent")
    return {"backend": "obrain", "browser_operations": sorted(set(FORM) | (
        set() if core_only else set(CREATES + EDITS))), "modes": ["term", "kill"],
        "transient_browser_operations": [] if core_only else [34],
        "po_sha": data["po_sha"], "react_sha": data["react_sha"]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--core-only", action="store_true", help="earlier two-operation suite only")
    parser.add_argument("--react-sha", default=REACT_SHA, help="expected frontend commit")
    parser.add_argument("--po-sha", default=PO_SHA, help="expected backend and Leptos commit")
    args = parser.parse_args()
    data = json.loads(args.artifact.read_text())
    print(json.dumps(verify(data, args.core_only, args.react_sha, args.po_sha), indent=2))
