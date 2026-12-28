"""Upgrade a published PO installation and give its data back to the same binary.

Pass the released orchestrator and then the candidate. Requires local Docker.
Only this invocation's fresh containers and directories are used. No database
address, credentials, volume, container name or production config is accepted.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import urlopen
from uuid import NAMESPACE_URL, UUID, uuid5

import serveur_po as po

# Same versions and digests as .github/workflows/parite-rest.yml.
NEO4J = "ghcr.io/this-rs/ci-mirror/neo4j:5.26.31@sha256:c7d25c0eeebfe125718d58b72ed5d663c85d0479047733845eb2237c67ce8069"
MEILI = "ghcr.io/this-rs/ci-mirror/meilisearch:v1.34.3@sha256:82767d2afc4fb6c3e4ebadb134ca6ef5687c894ae9e152928619393b1f331681"
LOCAL = "127.0.0.1"
DOCKER = ["docker", "--host", "unix:///var/run/docker.sock"]
SPACE = "/api/workspaces/upgrade"
NOTES = "/api/notes"
FIELDS = ("id", "project_id", "note_type", "content", "tags", "status")


def expected_account(email):
    # Both public releases identify the root account by its configured email.
    return dict(id=str(uuid5(NAMESPACE_URL, email)), email=email, is_root=True)


def check_account(me, email):
    expected = expected_account(email)
    require(isinstance(me, dict) and me.get("is_root") is True
            and all(me.get(k) == v for k, v in expected.items()),
            "unexpected identity or permissions on /auth/me")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def record(phase, **details):
    print(json.dumps({"phase": phase, **details}, ensure_ascii=False), flush=True)


def docker(*args):
    return subprocess.check_output(
        [*DOCKER, *args], text=True, timeout=300
    ).strip()


@contextmanager
def container(image, port, *options):
    cid = docker("run", "--rm", "-d", "-p", f"{LOCAL}::{port}", *options, image)
    try:
        address = docker("port", cid, f"{port}/tcp")
        host, actual = address.split(":")
        require(host == LOCAL and actual.isdigit(), f"unexpected publication: {address}")
        yield cid, address
    finally:
        docker("rm", "--force", "--volumes", cid)


@contextmanager
def databases(version):
    # Build two independent pairs, never clear the old pair to make room.
    key = secrets.token_hex(24)
    with ExitStack() as stack:
        # v0.0.20 always binds 0.0.0.0. Its two boots need a private bridge
        # apiece. The candidate still uses the two host loopback publications.
        network = None
        if version == "v0.0.20":
            network = "po-upgrade-" + secrets.token_hex(8)
            docker("network", "create", network)
            stack.callback(docker, "network", "rm", network)

        def link(alias):
            return ["--network", network, "--network-alias", alias] if network else []

        graph, bolt = stack.enter_context(container(
            NEO4J, 7687, "-e", "NEO4J_AUTH=none", "-e", 'NEO4J_PLUGINS=["apoc"]',
            "-e", "NEO4J_server_memory_heap_max__size=768m",
            "-e", "NEO4J_server_memory_pagecache_size=256m", *link("graph")))
        _, http = stack.enter_context(container(
            MEILI, 7700, "-e", f"MEILI_MASTER_KEY={key}", "-e", "MEILI_NO_ANALYTICS=true", *link("search")))
        deadline = time.monotonic() + 180
        while True:
            try:
                with urlopen(f"http://{http}/health", timeout=2):
                    pass
                answer = docker("exec", graph, "cypher-shell", "--format", "plain",
                                "MATCH (n) RETURN count(n) AS nodes;")
                require(answer.splitlines()[-1].strip() == "0", "new Neo4j is not empty")
                break
            except (OSError, subprocess.CalledProcessError):
                if time.monotonic() >= deadline:
                    raise
                time.sleep(2)
        yield {"NEO4J_URI": f"bolt://{bolt}", "MEILISEARCH_URL": f"http://{http}",
               "MEILISEARCH_KEY": key, "network": network}


def v20_command(root, binary, port, network):
    """Run the release as the unprivileged user in our already pulled, pinned Linux image."""
    require(network, "v0.0.20 requires its private network")
    return [*DOCKER, "run", "--rm", "--init", "--pull=never", "--network", network,
            "--user", f"{os.getuid()}:{os.getgid()}", "--publish", f"{LOCAL}:{port}:8080",
            "--volume", f"{binary.parent}:{binary.parent}:ro", "--volume", f"{root}:{root}",
            "--workdir", str(root), "-e", "HOME", "-e", "LD_LIBRARY_PATH", "-e", "RUST_LOG",
            "-e", "EMBEDDING_PROVIDER", "-e", "PO_UPDATE_CHECK", "-e", "MEILISEARCH_KEY", "-e", "STORAGE_BACKEND",
            "-e", "NEO4J_URI=bolt://graph:7687", "-e", "MEILISEARCH_URL=http://search:7700",
            "--entrypoint", str(binary), NEO4J, "serve", "--port", "8080", "--no-frontend"]


def marker(base, forward):
    name = ".po-migration-done" if forward else ".po-returned"
    data = json.loads((base / name).read_text())
    direction = ("default", "obrain") if forward else ("obrain", "default")
    require((data["source"], data["target"]) == direction, f"wrong direction in {name}")
    require(data["verified_at"] and sum(data["nodes"].values()) > 0
            and sum(data["relationships"].values()) > 0, f"empty verification in {name}")
    if not forward:
        require(data["given_to"]["neo4j"] and data["given_to"]["documents"] > 0,
                "return lacks Neo4j identity or indexed documents")
        require(data["given_to"].get("meili_created_at", {}).get("notes"),
                "return lacks the notes index creation time")
    record(name, nodes=data["nodes"], relationships=data["relationships"])


def partial_copy(root):
    return root / ".obrain.po-copy"


def stop_during_copy(process, root):
    """Only for the candidate started here, in this test's fresh directory."""
    stage = partial_copy(root)
    deadline = time.monotonic() + 180
    while process.poll() is None and time.monotonic() < deadline:
        if (root / "obrain" / ".po-migration-done").exists():
            break
        if stage.is_dir() and any(p.is_file() and p.stat().st_size for p in stage.rglob("*")):
            process.kill()
            require(process.wait(timeout=30) == -signal.SIGKILL, "candidate did not receive SIGKILL")
            require(not (root / "obrain").exists() and stage.is_dir()
                    and not (stage / ".po-migration-done").exists(), "copy already published or verified")
            written = sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())
            require(written > 0, "no partial data after SIGKILL")
            record("interrupted-copy", signal="SIGKILL", staged_bytes=written)
            return
        time.sleep(.001)
    raise AssertionError("did not observe an unfinished copy")


@contextmanager
def server(root, phase, binary, pair, *, backend="default", source=None, refusal=None, browser=None,
           legacy_version=None, interrupt=False, expect_source=False):
    """Run each phase in a fresh process, with migration.from present for one boot only."""
    base = root / "obrain"
    with socket.socket() as sock:
        sock.bind((LOCAL, 0))
        port = sock.getsockname()[1]
    url = f"http://{LOCAL}:{port}"
    env = {"HOME": str(root / "home"), "PATH": os.environ["PATH"], "RUST_LOG": "info",
           "LD_LIBRARY_PATH": str(binary.parent),
           "PO_UPDATE_CHECK": "off", "SERVER_BIND_ADDR": LOCAL, "EMBEDDING_PROVIDER": "disabled",
           "STORAGE_BACKEND": backend, "STORAGE_OBRAIN_PATH": str(base),
           "STORAGE_OBRAIN_CREATE": "0", **pair}
    network = env.pop("network", None)
    if source:
        env["STORAGE_MIGRATION_FROM"] = source
    flags = ["--no-frontend"]
    if browser:
        dist, state = browser
        flags = ["--leptos-only", "--frontend-path", str(dist.resolve())]
    command = [binary, "serve", "--port", str(port), *flags]
    if legacy_version == "v0.0.20":
        command = v20_command(root, binary, port, network)
    log = root / (phase + ".log")
    with log.open("wb") as stream:
        process = subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
    try:
        if interrupt:
            require(source == "default" and backend == "obrain" and not legacy_version, "unsafe interrupt")
            stop_during_copy(process, root)
            yield None
            return
        if refusal:
            code = process.wait(timeout=90)
            messages = log.read_text(errors="replace")
            require(code > 0 and refusal in messages, f"{phase}: missing refusal {refusal}")
            record(phase, refusal=refusal)
            yield None
            return
        deadline = time.monotonic() + 300
        while process.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(url + "/health", timeout=2):
                    break
            except OSError:
                time.sleep(.25)
        else:
            raise RuntimeError(f"{phase}: startup failed or timed out")
        messages = log.read_text(errors="replace")
        if expect_source:
            require("storage: staying on the source backend" in messages
                    and "an earlier copy stopped before it was whole" in messages
                    and "storage backend: obrain" not in messages, "partial copy was not rejected")
        elif backend == "obrain":
            require("storage backend: obrain" in messages, f"{phase}: source fallback")
        if source and not expect_source:
            proof = ("storage migration: content fingerprint verified" if source == "default"
                     else "storage way back: Neo4j holds all")
            require(proof in messages, f"{phase}: migration not verified")
            marker(base, source == "default")

        po.JETON.clear()
        code, result, _ = po.envoyer("POST", url + "/auth/login", po.COMPTE, 30, po.JSON)
        require(code == 200 and result["token"], f"{phase}: password login failed")
        po.JETON["authorization"] = "Bearer " + result["token"]

        def request(path, method="GET", body=None, *, missing=False):
            status, data, _ = po.demander(method, url + path, body, delai=60)
            expected = status == 404 if missing else 200 <= status < 300
            require(expected, f"{phase}: {method} {path}: {status} {str(data)[:180]}")
            return data

        check_account(request("/auth/me"), po.COMPTE["email"])
        request.origin = url
        yield request
        if browser:
            # Compare the real legacy links and the rendered rows after the
            # authenticated checks, on the very same reopened Obrain process.
            listing = request(NOTES + "?workspace_slug=upgrade&limit=50&offset=0&snapshot=true")
            ordered = [note["id"] for note in listing["items"]]
            require(len(ordered) == len(state["notes"]) and set(ordered) == state["notes"].keys(),
                    "wrong browser reference page")
            payload = dict(url=url, credentials=po.COMPTE, state=state, ordered=ordered)
            script = Path(__file__).resolve().parents[2] / "e2e/upgrade.cjs"
            subprocess.run(["node", str(script)], input=json.dumps(payload), text=True,
                           check=True, timeout=240)
        require(process.poll() is None, f"{phase}: unexpected process exit")
    except Exception:
        for line in log.read_text(errors="replace").splitlines()[-30:]:
            print(line[:420], file=sys.stderr)
        raise
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                status = process.wait(timeout=60)
                require(status in (0, -signal.SIGTERM, 128 + signal.SIGTERM),
                        f"{phase}: abnormal shutdown ({status})")
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise


def identifier(response):
    return str(UUID(response["id"]))


def fields(note):
    return {key: note[key] for key in FIELDS}


def add(read, state, number, text):
    payload = {"project_id": state["project"], "note_type": "tip" if number % 2 else "gotcha",
               "content": text, "tags": ["upgrade", f"case-{number}"]}
    # In the published servers the note and its initial links are separate
    # transactions. The orphan sweep can link the project between them.
    # Declare that same link first. Neo4j MERGE makes either ordering identical.
    kinds = ("project", "task", "plan") if number in (27, 29) else (
        "project", "task" if number % 2 else "plan")
    anchors = [dict(entity_type=kind, entity_id=state[kind]) for kind in kinds]
    note_id = identifier(read(NOTES, "POST", dict(payload, anchors=anchors)))
    state["anchors"][note_id] = anchors
    state["notes"][note_id] = dict(payload, id=note_id, status="active")
    return note_id


def remove(read, state, note_id):
    read(f"{NOTES}/{note_id}", "DELETE")
    del state["notes"][note_id]
    del state["anchors"][note_id]
    state["deleted"].append(note_id)


def seed(read, root, version):
    workspace = identifier(read("/api/workspaces", "POST", {
        "name": "Upgrade", "slug": "upgrade", "metadata": {"provenance": version}}))
    project = identifier(read("/api/projects", "POST", {
        "name": "Fixture", "slug": "fixture", "root_path": str(root / "project")}))
    read(SPACE + "/projects", "POST", {"project_id": project})
    plan = identifier(read("/api/plans", "POST", {
        "project_id": project, "title": "Passage", "description": "Données antérieures", "priority": 2}))
    task = identifier(read(f"/api/plans/{plan}/tasks", "POST", {
        "title": "Vérifier", "description": "Vérifier la reprise", "steps": [{"description": "Relire"}]}))
    step = identifier(read(f"/api/tasks/{task}")["steps"][0])
    decision = identifier(read(f"/api/tasks/{task}/decisions", "POST", {
        "description": "Conserver les UUID", "rationale": "Références durables",
        "alternatives": ["Recréer les liens"]}))
    state = dict(version=version, workspace=workspace, project=project, plan=plan, task=task, step=step, decision=decision,
                 notes={}, anchors={}, deleted=[], search={})
    for n in range(26):
        add(read, state, n, f"Note du dépôt {n} — déjà écrite\nLigne 2")
    state["search"]["orchiddepot"] = add(read, state, 27, "orchiddepot témoin historique")
    remove(read, state, add(read, state, 28, "Supprimée avant la migration"))
    settle_anchors(read, state)
    return state


def settle_anchors(read, state):
    """The published versions write a note, then its links. Their orphan sweep can pass in between and
    link the note to its project: from then on, that link is a part of what the upgrade must keep."""
    fallback = dict(entity_type="project", entity_id=state["project"])
    for note_id, asked in state["anchors"].items():
        anchors = read(f"{NOTES}/{note_id}")["anchors"]
        if any(link["entity_type"] == "project" for link in anchors):
            state["anchors"][note_id] = [*asked, fallback]


def change(read, state):
    changed, deleted = list(state["notes"])[:2]
    patch = {"content": "Modifiée sur Obrain", "status": "needs_review", "tags": ["changed"]}
    read(f"{NOTES}/{changed}", "PATCH", patch)
    state["notes"][changed].update(patch)
    remove(read, state, deleted)
    state["search"]["orchidretour"] = add(read, state, 29, "orchidretour créée sur Obrain")


def indexed_notes(response, state):
    # The PO search endpoint joins hits to live graph nodes. It can hide both
    # a deleted document and stale content in a surviving document.
    rows = response["results"]
    require(response["total"] == len(rows) == len(state["notes"]), "wrong raw notes index size")
    actual = {row["id"]: fields(row) for row in rows}
    require(len(actual) == len(rows), "duplicate raw index entry")
    require(set(actual).isdisjoint(state["deleted"]), "deleted document still indexed")
    require(actual == state["notes"], "raw index fields differ from the expected notes")
    return sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()


def verify_index(pair, state, phase):
    # Only the ephemeral Meilisearch pair from databases(). No PO session
    # headers, inherited proxies or redirects are involved in this read.
    target = urlsplit(pair["MEILISEARCH_URL"])
    require(target.scheme == "http" and target.hostname == LOCAL and target.port,
            "expected the isolated search service")
    deadline = time.monotonic() + 45
    while True:
        try:
            client = HTTPConnection(LOCAL, target.port, timeout=5)
            try:
                client.request("GET", "/indexes/notes/documents?limit=100",
                               headers={"Authorization": "Bearer " + pair["MEILISEARCH_KEY"]})
                response = client.getresponse()
                require(response.status == 200, f"notes index: HTTP {response.status}")
                digest = indexed_notes(json.load(response), state)
            finally:
                client.close()
            record("search-index", version=state["version"], stage=phase, documents=len(state["notes"]),
                   absent=len(state["deleted"]), observed_sha256=digest)
            return digest
        except AssertionError:
            # Meilisearch applies submitted updates asynchronously.
            if time.monotonic() >= deadline:
                raise
            time.sleep(.4)


def check_pages(read, expected, kind, snapshot):
    query = "workspace_slug=upgrade" + ("&note_type=" + kind if kind else "")
    if snapshot:
        query += "&snapshot=true"
    required = {key: note for key, note in expected.items() if not kind or note["note_type"] == kind}
    rows, revisions = [], set()
    for offset in range(0, len(required), 7):
        page = read(f"{NOTES}?{query}&offset={offset}&limit=7")
        require(page["total"] == len(required), f"wrong total for {query}")
        require(len(page["items"]) == min(7, len(required) - offset), f"short page at {offset}")
        rows.extend(fields(n) for n in page["items"])
        if snapshot:
            revisions.add(page["revision"])
    require(len(rows) == len(required) and {n["id"]: n for n in rows} == required,
            f"missing, duplicated or changed notes for {query}")
    if snapshot:
        require(len(revisions) == 1 and all(revisions), f"mixed snapshots for {query}")


def check_anchors(note, expected):
    def targets(links):
        return sorted((link["entity_type"], link["entity_id"]) for link in links)

    actual, wanted = targets(note["anchors"]), targets(expected)
    require(actual == wanted, f"wrong anchors for {note['id']}: {actual} != {wanted}")


def verify(read, state, phase, snapshot=False):
    workspace = read(SPACE)
    require(workspace["id"] == state["workspace"] and workspace["metadata"]["provenance"] == state["version"],
            "workspace changed")
    require([p["id"] for p in read(SPACE + "/projects")] == [state["project"]], "lost membership")
    require(read("/api/projects/fixture")["id"] == state["project"], "project changed")
    plan = read("/api/plans/" + state["plan"])
    require(plan["plan"]["id"] == state["plan"] and plan["plan"]["title"] == "Passage"
            and [t["task"]["id"] for t in plan["tasks"]]
            == [state["task"]], "plan or task link changed")
    task = read("/api/tasks/" + state["task"])
    require(task["task"]["id"] == state["task"] and task["task"]["title"] == "Vérifier"
            and [(s["id"], s["description"]) for s in task["steps"]] == [(state["step"], "Relire")],
            "task or steps changed")
    require([d["id"] for d in task["decisions"]] == [state["decision"]], "lost decision link")
    decision = read("/api/decisions/" + state["decision"])
    require(decision["id"] == state["decision"] and decision["description"] == "Conserver les UUID"
            and decision["rationale"] == "Références durables"
            and decision["alternatives"] == ["Recréer les liens"], "decision changed")
    for kind in ("", "tip"):
        check_pages(read, state["notes"], kind, snapshot)
    for note_id, expected in state["notes"].items():
        detail = read(f"{NOTES}/{note_id}")
        require(fields(detail) == expected, f"changed detail {note_id}")
        check_anchors(detail, state["anchors"][note_id])
    for note_id in state["deleted"]:
        read(f"{NOTES}/{note_id}", missing=True)
    for token, note_id in state["search"].items():
        deadline = time.monotonic() + 45
        while note_id not in {hit["note"]["id"] for hit in read(f"{NOTES}/search?q={token}")}:
            require(time.monotonic() < deadline, f"missing search document {note_id}")
            time.sleep(.4)
    digest = sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    record(phase, version=state["version"], notes=len(state["notes"]), removed=state["deleted"], project=state["project"],
           anchors=sum(map(len, state["anchors"].values())), task=state["task"],
           decision=state["decision"], verified_sha256=digest)


def loss_rounds(state):
    # One row from the old version and one created on the new engine.
    ids = {token: state["search"][token] for token in ("orchiddepot", "orchidretour")}
    require(len(set(ids.values())) == 2, "expected two distinct notes")
    previous = {i: state["notes"][i]["content"] for i in ids.values()}
    rounds = []
    for index in range(1, 4):
        changes = [dict(id=i, previous=previous[i], content=f"{token} après reprise {index}")
                   for token, i in ids.items()]
        rounds.append(changes)
        previous = {n["id"]: n["content"] for n in changes}
    return rounds


def verify_recovery(report, rounds):
    require(len(report["rounds"]) == len(rounds) == 3, "missing loss round")
    last = 0
    for actual, expected in zip(report["rounds"], rounds):
        require(actual["ids"] == [n["id"] for n in expected] and actual["dropped"] >= 2,
                "missing targeted writes")
        require(actual["sequence"] == actual["checkpoint"] and int(actual["sequence"]) > last,
                "wrong or repeated recovery checkpoint")
        last = int(actual["sequence"])


def visit_profile(read, profile, state, *, old=False):
    payload = dict(profile=profile, url=read.origin, task=state["task"], version=state["version"])
    script = Path(__file__).resolve().parents[2] / "e2e/profile.cjs"
    if old:
        payload["credentials"] = po.COMPTE
        subprocess.run(["node", str(script)], input=json.dumps(payload), text=True, check=True, timeout=90)
        return
    payload["account"] = expected_account(po.COMPTE["email"])
    payload["rounds"] = loss_rounds(state)

    def write(note):
        read(f"{NOTES}/{note['id']}", "PATCH", {"content": note["content"]})

    with subprocess.Popen(["node", str(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as child:
        try:
            child.stdin.write(json.dumps(payload))
            child.stdin.close()
            with ThreadPoolExecutor(max_workers=2) as pool:
                for index, changes in enumerate(payload["rounds"]):
                    require(select.select([child.stdout], [], [], 120)[0], "no profile signal")
                    require(child.stdout.readline().strip() == f"ready-for-migrated-note {index}",
                            "wrong profile barrier")
                    list(pool.map(write, changes))
                    for change in changes:
                        state["notes"][change["id"]]["content"] = change["content"]
            require(child.wait(timeout=100) == 0, "migrated screen did not converge")
            report = json.loads(child.stdout.read())
            verify_recovery(report, payload["rounds"])
            require(report.get("same_root_account") is True, "browser identity was not checked")
            record(**report)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def run(old, candidate, browser_dist=None, version="v0.0.21"):
    require(not old.samefile(candidate), "expected two distinct binaries")
    with tempfile.TemporaryDirectory(prefix="po-upgrade-") as directory, ExitStack() as stack:
        root = Path(directory).resolve()
        (root / "home").mkdir()
        (root / "project").mkdir()
        (root / ".env").touch()
        po.COMPTE["password"] = secrets.token_hex(16)
        (root / "config.yaml").write_text(f"""
setup_completed: true
server:
  bind_addr: "{LOCAL}"
  serve_frontend: false
auth:
  jwt_secret: "{secrets.token_hex(32)}"
  root_account:
    email: "{po.COMPTE['email']}"
    name: Banc
    password_hash: "{po.COMPTE['password']}"
""")
        before = stack.enter_context(databases(version))
        profile = stack.enter_context(tempfile.TemporaryDirectory(prefix="po-upgrade-profile-"))
        isolated = {"NEO4J_URI": "bolt://127.0.0.1:1", "MEILISEARCH_URL": "http://127.0.0.1:1"}
        with server(root, "legacy", old, before, legacy_version=version) as read:
            state = seed(read, root, version)
            verify(read, state, "legacy")
            verify_index(before, state, "legacy")
            if browser_dist:
                visit_profile(read, profile, state, old=True)
        with server(root, "interrupt", candidate, before, backend="obrain", source="default", interrupt=True):
            pass
        with server(root, "unfinished", candidate, isolated, backend="obrain",
                    refusal="stopped before it was whole"):
            pass
        with server(root, "fallback", candidate, before, backend="obrain",
                    source="default", expect_source=True) as read:
            verify(read, state, "fallback")
            verify_index(before, state, "fallback")
        # A partial directory is operator evidence. Quarantine only our own
        # disposable copy, after all processes have exited, then retry.
        require(not (root / "obrain").exists(), "partial copy became visible")
        partial_copy(root).rename(root / "quarantined-copy")
        with server(root, "upgrade", candidate, before, backend="obrain", source="default") as read:
            verify(read, state, "upgrade", snapshot=True)
            change(read, state)
            verify(read, state, "obrain-writes", snapshot=True)
        browser = (browser_dist, state) if browser_dist else None
        with server(root, "reopen", candidate, isolated, backend="obrain", browser=browser) as read:
            verify(read, state, "reopen", snapshot=True)
            if browser_dist:
                visit_profile(read, profile, state)
                verify(read, state, "after-profile-loss", snapshot=True)
        with server(root, "stale-source", candidate, before, refusal="storage rollback refused"):
            pass
        after = stack.enter_context(databases(version))
        with server(root, "return", candidate, after, source="obrain") as read:
            verify(read, state, "return")
            verify_index(after, state, "return")
        with server(root, "reopen-return", candidate, after) as read:
            verify(read, state, "reopen-return")
            verify_index(after, state, "reopen-return")
        with server(root, "wrong-neo4j", candidate, before, refusal="storage way back refused"):
            pass
        # A nonempty search service can belong to a different generation even
        # when the Neo4j identity is correct. Keep its matching access key.
        wrong_index = dict(before, NEO4J_URI=after["NEO4J_URI"])
        with server(root, "wrong-meili", candidate, wrong_index, refusal="storage way back refused"):
            pass
        with server(root, "returned-base", candidate, isolated, backend="obrain",
                    refusal="storage backend refused"):
            pass
        with server(root, "legacy-return", old, after, legacy_version=version) as read:
            verify(read, state, "legacy-return")
            verify_index(after, state, "legacy-return")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--version", choices=("v0.0.20", "v0.0.21"), default="v0.0.21")
    parser.add_argument("--browser-dist", type=Path, help="check the migrated data in dist/next with Chromium")
    args = parser.parse_args()
    run(args.old.resolve(), args.candidate.resolve(), args.browser_dist, args.version)
