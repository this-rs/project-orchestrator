"""Audit 95 historical test scenarios offline (Python 3.10+).

python3 e2e/write_scenarios.py
python3 e2e/write_scenarios.py --sha <full-run-head> --jobs jobs.json

Use an Actions jobs array with run_id and head_sha or {id, head_sha, jobs}
when run metadata comes separately from an Actions query filtered by commit.
Use a trusted export for one attempt and check out the tree for that SHA.
The static audit awards no passes. This counts named test steps, not production
parity or individual requests inside a grouped scenario. W008 checks retirement,
W063 uses in-memory transport, W076 a completed plan without agent executions,
and W089 disposable local vault fixtures.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
# Pin the reviewed assignment, including the groups of operations and aliases.
ASSIGNMENT = "bb74254dab1b3e1bd566442d11b2940cf9f97e2490d27c820cb99a6014790cf8"
EXTRA = {
    "W076": {
        "Exercise the persisted task routes and form writes": (
            "obrain_recovers_four_git_targets_after_process_exit ... ok",
            "run_limits_follow_the_checkpoint_and_keep_session_tokens_separate ... ok"),
        "Check HTTP contracts separately from persistence (isolated fixtures)": (
            "--test api_contract", "a_plan_runs", "plan_run_http_survives_obrain_restart",
            "--exact", 'grep -Fx "test $name ... ok"'),
    },
    "W089": {
        "Check disposable vault answers and grant lifetime in the Rust backend": (
            "two_answers_to_one_request_cannot_both_succeed", "--lib", "--exact",
            'grep -Fx "test $name ... ok"'),
        "Confirm the four native vault commands from an isolated Leptos test page": (
            "cargo build --locked --example w089", "--test vault_w089", "--include-ignored",
            "native_vault_four_writes_survive_two_reopens", "--exact",
            "leptos_vault_fixture_drives_the_four_native_writes", 'grep -Fx "test $name ... ok"'),
    },
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_tokens(source, label, tokens):
    for token in tokens:
        require(token in source, f"{label} missing {token}")


def workflow_commands(text):
    """Recognize upgrade.yml's current job and step layout, not arbitrary YAML."""
    found = {}
    for job in ("round-trip", "persistence"):
        parts = re.split(rf"^  {job}:\s*$", text, flags=re.M)
        require(len(parts) == 2, f"missing or duplicate job {job}")
        body = re.split(r"^  \S", parts[1], maxsplit=1, flags=re.M)[0]
        for step in re.split(r"^      - ", body, flags=re.M)[1:]:
            title, _, rest = step.partition("\n")
            if not title.startswith("name: "):
                continue
            key = job, title[6:].strip()
            require(key not in found, f"duplicate workflow step {key}")
            run = re.split(r"^        run: ", rest, flags=re.M)
            if len(run) == 2:
                found[key] = "\n".join(line for line in run[1].splitlines()
                                       if not line.lstrip().startswith("#"))
    return found


def audit(root, manifest=HERE / "write_scenarios.tsv"):
    text = manifest.read_text(encoding="utf-8")
    require(hashlib.sha256(text.encode()).hexdigest() == ASSIGNMENT, "unreviewed mapping")
    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    require([r["id"] for r in rows] == [f"W{i:03}" for i in range(1, 96)], "expected W001..W095")
    commands = workflow_commands((root / ".github/workflows/upgrade.yml").read_text())
    inventory = (root / "docs/parity/inventory.tsv").read_text()
    routes = {(r[2], r[1]) for r in csv.reader(inventory.splitlines(), delimiter="\t") if r and r[0] == "R"}

    def source(name, *tokens):
        body = (root / name).read_text(encoding="utf-8")
        require(body.strip(), f"empty file {name}")
        check_tokens(body, name, tokens)
        return body

    source("e2e/compare-writes.sh", "_runner.py", "verify_comparison forms form forms",
           "verify_comparison spaces form spaces", "verify_comparison skills-import skills skills --with-import")
    source("e2e/form_runner.py", '"skills.cjs" if skills_only else "forms.cjs"', '["node", HERE / browser_script')
    source("e2e/forms.cjs", "require('./spaces.cjs')")
    source("e2e/verify_forms.py", "lost AFFECTS relation", "superseded_by")
    source("e2e/skills_runner.py", "skills_only=True, with_import=args.with_import")
    source("e2e/skills.cjs", "submit(80,", "submit(81,", "submit(82,")
    source("front/examples/w063.rs", "ProvidersSeen")
    source("e2e/w063.cjs", "transport: 'in-memory'", "operation: 'W063'")
    source("e2e/w063.test.cjs")
    source("e2e/plan-run-upgrade.test.cjs")
    source("tests/api_contract.rs", "fn a_plan_runs()", "fn plan_run_http_survives_obrain_restart()")
    source("src/runner/repositories/obrain_restart.rs", "fn obrain_recovers_four_git_targets_after_process_exit(")
    source("src/runner/runner.rs", "fn run_limits_follow_the_checkpoint_and_keep_session_tokens_separate(")
    source("src/modules/vault.rs", "fn two_answers_to_one_request_cannot_both_succeed(")
    source("tests/vault_w089.rs", "e2e/vault-fixture.cjs", "fn native_vault_four_writes_survive_two_reopens(",
           "fn leptos_vault_fixture_drives_the_four_native_writes(")
    source("front/examples/w089.rs")
    source("e2e/vault-fixture.cjs", "w089_bg.wasm")
    source("e2e/vault-upgrade.test.cjs")
    required = {}
    for row in rows:
        ident, file = row["id"], row["scenario"]
        group = row["contract"].split(" | ")
        require(len(group) == len(row["operation"].split(" / ")), f"operation count {ident}")
        script = source(file)
        for contract in group:
            verb, path = contract.split()
            require(((verb, path) in routes) == (ident != "W008"), f"unexpected inventory for {ident}")
            parts = re.sub(r"\{[^}]+\}", "", path).split("/")[2:]
            # Some routes are assembled dynamically or observed in the comparison verifier.
            markers = {"W003": ["backfill-", "embeddings"], "W004": ["backfill-", "synapses"],
                       "W008": ["retired: 8"], "W025": ["decisions"], "W042": ["notes"]}
            check_tokens(script, ident, markers.get(ident, parts))
        key = "round-trip", row["round_trip_step"]
        indirect = file in ("e2e/forms.cjs", "e2e/skills.cjs", "e2e/spaces.cjs")
        invocation = "bash e2e/compare-writes.sh" if indirect else f"node {file}"
        command = commands.get(key, "")
        require(re.search(r"(?:^|\s)" + re.escape(invocation) + r"(?:\s|$)", command), f"missing {key}: {invocation}")
        if ident == "W063":
            check_tokens(command, ident, ("node --test e2e/w063.test.cjs", "cargo test --locked --example w063"))
        if ident == "W076":
            check_tokens(command, ident, ("node --test e2e/plan-run-upgrade.test.cjs",))
        required[ident] = [key]
        for step, tokens in EXTRA.get(ident, {}).items():
            key = "persistence", step
            check_tokens(commands.get(key, ""), key, tokens)
            required[ident].append(key)
    return required


def green(entry):
    return entry.get("status") == "completed" and entry.get("conclusion") == "success"


def evaluate(required, data, sha):
    require(re.fullmatch("[0-9a-f]{40}", sha), "expected full lowercase head SHA")
    meta = data if isinstance(data, dict) else {}
    jobs = data if isinstance(data, list) else meta["jobs"]
    require(isinstance(jobs, list) and jobs, "missing jobs")
    require(meta.get("head_sha", sha) == sha, "unexpected run SHA")
    run_id = jobs[0]["run_id"]
    require(type(run_id) is int and run_id > 0, "missing run ID")
    for key in ("id", "run_id"):
        require(meta.get(key, run_id) == run_id, "unexpected run ID")
    wanted = {step for group in required.values() for step in group}
    attempts, seen_ids, seen_names, observed = set(), set(), set(), {}
    jobs_ok = True
    for job in jobs:
        name = job["name"]
        require(job["run_id"] == run_id, "mixed runs")
        require(job.get("head_sha", meta.get("head_sha")) == sha, "wrong or missing job SHA")
        attempts.add(job.get("run_attempt", meta.get("run_attempt")))
        require(len(attempts) == 1 and meta.get("run_attempt", next(iter(attempts))) in attempts,
                "mixed attempts")
        require(name not in seen_names and job["id"] not in seen_ids, "duplicate job")
        require(type(job["id"]) is int and job["id"] > 0, "invalid job ID")
        seen_ids.add(job["id"])
        seen_names.add(name)
        jobs_ok &= green(job)
        numbers = set()
        for step in job.get("steps") or []:
            key = name, step["name"]
            if key not in wanted:
                continue
            number = step["number"]
            require(type(number) is int and number > 0 and number not in numbers and key not in observed,
                    f"invalid or ambiguous step {key}")
            numbers.add(number)
            observed[key] = {"job_id": job["id"], "number": number, "passed": green(step)}
    missing = {f"{job} / {step}": [i for i, group in required.items() if (job, step) in group]
               for job, step in sorted(wanted) if not observed.get((job, step), {}).get("passed")}
    unproven = sorted({i for group in missing.values() for i in group})
    complete = jobs_ok and not missing
    return {"head_sha": sha, "run_id": run_id, "mapped": len(required), "complete": complete,
            "passed": len(required) - len(unproven), "unproven": unproven, "missing_or_failed": missing,
            "jobs_green": jobs_ok and seen_names >= {"round-trip", "persistence"},
            "steps": [{"job": j, "name": s, **observed[j, s]} for j, s in sorted(observed)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--jobs", type=Path)
    parser.add_argument("--sha")
    args = parser.parse_args()
    if bool(args.jobs) != bool(args.sha):
        parser.error("--jobs and --sha must be provided together")
    try:
        required = audit(args.root)
        if not args.jobs:
            print(json.dumps({"mapped": len(required), "passed": None, "mode": "static"}))
            return 0
        result = evaluate(required, json.loads(args.jobs.read_text()), args.sha)
        print(json.dumps(result, indent=2))
        return 0 if result["complete"] else 1
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
        print(f"Invalid evidence: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
