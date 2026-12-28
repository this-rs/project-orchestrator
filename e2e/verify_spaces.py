#!/usr/bin/env python3
"""Verify the opt-in workspace browser proof after checking the base suite."""
from argparse import ArgumentParser
import json
from pathlib import Path
from uuid import UUID

from verify_forms import PHASES, SLUGS, require, verify


OWNERS = ("leptos", "react")
KINDS = ("resources", "components")
SLUG_ERROR = "Use 2–64 lowercase letters (a–z), digits or hyphens. No leading or trailing hyphen."


def expected_phase(phase, ids, projects):
    """Derive the oracle from the fixture semantics and persisted IDs only."""
    result = dict(ids=ids, writes=[], invalid=[], reads=[], dom=[], guards=[])
    base = "/api/workspaces"
    workspaces = sorted([ids["primary"], *(ids[c]["id"] for c in OWNERS)])

    def guard(stage):
        services = []
        if phase != "write":
            for slug in sorted(SLUGS):
                name = "Form " + slug
                source = dict(file="Cargo.toml", line=0, method="project", package=name)
                services.append(dict(name=name, workspace_id=ids["primary"], component_type="Service",
                                     runtime="", description="", tags=[], config=dict(derived_from=source)))
        result["guards"].append(dict(
            stage=stage, name="Forms Proof", slug="forms-proof", id=ids["primary"],
            resources=[], components=services, projects=sorted(projects),
            workspaces=[ids["primary"]] if stage == "initial" else workspaces,
        ))

    def space(owner, edited):
        return dict(id=ids[owner]["id"], name=("Revised " if edited else "Witness ") + owner,
                    slug="witness-" + owner, description=("Details " + owner if edited else ""),
                    metadata=None)

    def inputs(owner, kind):
        if kind == "resources":
            return dict(name="Schema " + owner, resource_type="other",
                        file_path=f"spec/{owner}.json", url=f"https://example.invalid/{owner}.json",
                        format="json", version="1.2", description="Contract " + owner)
        return dict(name="Worker " + owner, component_type="service", runtime="rust",
                    tags=["this", "obrain", owner], description="Job " + owner)

    def asset(owner, kind):
        row = dict(inputs(owner, kind), id=ids[owner][kind], workspace_id=ids[owner]["id"])
        if kind == "resources":
            row.update(resource_type="Other", metadata=None, project_id=None)
        else:
            row.update(component_type="Service", config=None)
        return row

    def snapshot(edited):
        stage = "edited" if edited else "created"
        guard(stage)
        for owner in OWNERS:
            workspace = space(owner, edited)
            assets = {k: dict(detail=asset(owner, k), listed=[ids[owner][k]]) for k in KINDS}
            result["reads"].append(dict(stage=stage, workspace=workspace, projects=[], **assets))
            for client in OWNERS:
                result["dom"].append(dict(
                    stage=stage, client=client, name=workspace["name"], slug=workspace["slug"],
                    description=workspace["description"], resource="Schema " + owner,
                    file_path=f"spec/{owner}.json", component="Worker " + owner, runtime="rust",
                ))

    def submission(client, number, path, body, ack, invalid=None):
        if invalid:
            result["invalid"].append(dict(client=client, number=number, reason=invalid))
        result["writes"].append(dict(
            client=client, number=number, method="PATCH" if number == 91 else "POST",
            path=path, body=body, status=200 if number == 91 else 201, ack=ack,
        ))

    if phase == "write":
        guard("initial")
        for client in OWNERS:
            row = space(client, False)
            submission(client, 90, base, dict(name=row["name"]), dict(row, description=None),
                       "disabled" if client == "react" else "Name is required")
            for number, kind in enumerate(KINDS, 94):
                submission(client, number, f"{base}/{row['slug']}/{kind}",
                           inputs(client, kind), asset(client, kind),
                           "File path is required" if number == 94 else None)
        snapshot(False)
    elif phase == "read-and-clear":
        snapshot(False)
        for owner, editor in zip(OWNERS, reversed(OWNERS)):
            row = space(owner, True)
            submission(editor, 91, f"{base}/{row['slug']}",
                       dict(name=row["name"], description=row["description"]), row, SLUG_ERROR)
        snapshot(True)
    elif phase == "read-deleted":
        snapshot(True)
    else:
        raise ValueError("unexpected workspace phase")
    return result


def verify_spaces(data):
    require([run["mode"] for run in data["runs"]] == ["term", "kill"], "restart modes")
    seen = set()
    for run in data["runs"]:
        phases = run["phases"]
        require([p["phase"] for p in phases] == list(PHASES), "workspace phase sequence")
        first = phases[0]
        ids = first.get("spaces", {}).get("ids", {})
        require(set(ids) == {"primary", *OWNERS}, "missing workspace fixtures")
        entities = [ids["primary"]]
        for client in OWNERS:
            require(set(ids[client]) == {"id", *KINDS}, "missing asset identity")
            entities.extend(ids[client].values())
        projects = [p["id"] for p in first["plan"]["projects"]]
        require(len(set(projects)) == len(projects) == 4, "primary projects")
        for uid in entities:
            require(isinstance(uid, str) and str(UUID(uid)) == uid and UUID(uid).int != 0,
                    "invalid workspace identity")
            require(uid not in seen and uid not in projects, "duplicate or reused identity")
            seen.add(uid)
        for phase in phases:
            proof = phase.get("spaces", {})
            expected = expected_phase(phase["phase"], ids, projects)
            require(proof.keys() == expected.keys(), "missing or unknown workspace evidence")
            for key, value in expected.items():
                require(proof[key] == value, f"{run['mode']}/{phase['phase']}: invalid spaces.{key}")
    return [90, 91, 94, 95]


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--react-sha", required=True)
    parser.add_argument("--po-sha", required=True)
    args = parser.parse_args()
    evidence = json.loads(args.artifact.read_text())
    summary = verify(evidence, False, args.react_sha, args.po_sha)
    summary["workspace_operations"] = verify_spaces(evidence)
    summary["browser_operations"] = sorted(set(summary["browser_operations"] +
                                               summary["workspace_operations"]))
    print(json.dumps(summary, indent=2))
