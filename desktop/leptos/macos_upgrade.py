"""Upgrade a synthetic v0.0.21 installation on a disposable Apple Silicon runner."""
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import plistlib
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen
from uuid import UUID

from build import verify as verify_bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests/parite"))
import upgrade as up
from upgrade import LOCAL, po, record, require

VERSION = "v0.0.21"
NAME = "Project Orchestrator.app"
ID = "holdings.ffs.project-orchestrator"
ISOLATED = {"NEO4J_URI": "bolt://127.0.0.1:1", "MEILISEARCH_URL": "http://127.0.0.1:1"}


def port():
    with socket.socket() as sock:
        sock.bind((LOCAL, 0))
        return sock.getsockname()[1]


def environment(root):
    # No inherited account, API credentials, signing identity or storage overrides.
    return {"HOME": str(root / "home"), "CFFIXED_USER_HOME": str(root / "home"),
            "TMPDIR": str(root / "tmp"), "PATH": os.environ["PATH"], "RUST_LOG": "info",
            "EMBEDDING_PROVIDER": "disabled", "PO_UPDATE_CHECK": "off"}


@contextmanager
def process(root, label, command, env):
    log = root / (label + ".log")
    with log.open("wb") as stream:
        child = subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        yield child
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)


def ready(child, url, label, *, desktop=False):
    end = time.monotonic() + 120
    while child.poll() is None and time.monotonic() < end:
        try:
            with urlopen(url + "/health", timeout=2) as response:
                if not desktop:
                    return
                # v0.0.21 returns HTTP 200 even when only Neo4j is available.
                services = json.load(response).get("services") or {}
                if all(services.get(name) == "connected" for name in ("neo4j", "meilisearch")):
                    record("historical-services", neo4j="connected", meilisearch="connected")
                    return
        except OSError:
            pass
        time.sleep(.5)
    raise RuntimeError(f"{label} failed to become ready (exit {child.poll()})")


@contextmanager
def databases(root, artifacts):
    # These are the same versions as tests/parite/upgrade.py. Hosted macOS
    # runners use the native distributions instead of Docker for Linux.
    subprocess.run(["tar", "-xzf", artifacts / "graph.tar.gz", "-C", root], check=True)
    graph = root / "neo4j-community-5.26.31"
    apoc, = (graph / "labs").glob("apoc-*-core.jar")
    shutil.copy2(apoc, graph / "plugins")
    bolt = f"{LOCAL}:{port()}"
    config = graph / "conf/neo4j.conf"
    settings = {
        "dbms.security.auth_enabled": "false",
        "server.default_listen_address": LOCAL,
        "server.bolt.enabled": "true", "server.bolt.listen_address": bolt,
        "server.bolt.advertised_address": bolt,
        "server.http.enabled": "false", "server.https.enabled": "false",
        "server.memory.heap.initial_size": "256m", "server.memory.heap.max_size": "768m",
        "server.memory.pagecache.size": "256m", "dbms.security.procedures.unrestricted": "apoc.*",
    }
    keep = [line for line in config.read_text().splitlines() if line.partition("=")[0].strip() not in settings]
    config.write_text("\n".join(keep + [f"{k}={v}" for k, v in settings.items()]) + "\n")
    env = environment(root)
    java = dict(env, JAVA_HOME=os.environ["JAVA_HOME"], NEO4J_HOME=str(graph))
    uri = "bolt://" + bolt
    with ExitStack() as stack:
        graph_process = stack.enter_context(process(root, "graph", [graph / "bin/neo4j", "console"], java))
        deadline = time.monotonic() + 150
        while graph_process.poll() is None and time.monotonic() < deadline:
            check = subprocess.run([graph / "bin/cypher-shell", "-a", uri, "--format", "plain",
                                    "MATCH (n) WITH count(n) AS nodes RETURN apoc.version() AS apoc, nodes;"],
                                   cwd=root, env=java, stdin=subprocess.DEVNULL, capture_output=True,
                                   text=True, timeout=30)
            if check.returncode == 0:
                require(check.stdout.strip().rpartition(",")[2].strip() == "0", "graph not empty")
                break
            time.sleep(2)
        else:
            raise RuntimeError("Neo4j with APOC did not start")
        address = f"{LOCAL}:{port()}"
        key = secrets.token_hex(24)
        search = stack.enter_context(process(
            root, "search", [artifacts / "search", "--http-addr", address, "--no-analytics",
                             "--db-path", root / "search-db"], dict(env, MEILI_MASTER_KEY=key)))
        url = "http://" + address
        ready(search, url, "Meilisearch")
        yield {"NEO4J_URI": uri, "MEILISEARCH_URL": url, "MEILISEARCH_KEY": key}


def executable(app, legacy):
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    require(info["CFBundleIdentifier"] == (ID if legacy else ID + ".leptos"), "wrong bundle ID")
    if legacy:
        require("v" + info["CFBundleShortVersionString"] == VERSION, "wrong historical app version")
    name = info["CFBundleExecutable"]
    program = app / "Contents/MacOS" / name
    require(name == Path(name).name and program.is_file() and not program.is_symlink()
            and os.access(program, os.X_OK), "wrong app program")
    return program


def legacy_profile(root, pair):
    po.COMPTE["password"] = secrets.token_hex(16)
    path = root / "home/Library/Application Support/project-orchestrator/config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "setup_completed": True, "infra_mode": "external",
        "server": {"port": port(), "bind_addr": LOCAL},
        # The splash calls net::configured_endpoints directly on this YAML.
        # Environment overrides alone only reach the engine, not the splash.
        "neo4j": {"uri": pair["NEO4J_URI"]},
        "meilisearch": {"url": pair["MEILISEARCH_URL"]},
        "storage": {"backend": "default"},
        "desktop": {"http_enabled": True, "http_bind_addr": LOCAL},
        "chat": {"provider": "none", "auto_update_app": False, "auto_update_cli": False,
                 "process_path": "/test-profile/private-path"},
        "auth": {"jwt_secret": secrets.token_hex(32), "root_account": {
            "name": "Desktop", "email": po.COMPTE["email"], "password_hash": po.COMPTE["password"]}},
    }))
    return path


def candidate_profile(root, original):
    # The fixture writes JSON-compatible YAML. Keep unknown fields, including
    # nested preferences and inactive migration settings, in the new profile.
    config = json.loads(original)
    storage = config.setdefault("storage", {})
    require(isinstance(storage, dict) and storage.get("backend", "default") == "default",
            "expected the historical source backend")
    migration = storage.get("migration", {})
    require(isinstance(migration, dict) and migration.get("from") is None
            and all(migration.get(key) is None or migration[key] is False
                    for key in ("rollback", "disposable")), "unexpected migration in the profile")
    config.setdefault("desktop", {})["http_enabled"] = False
    storage.update(backend="obrain", obrain_path=str(root / "obrain"), obrain_create=False)
    path = root / "config.yaml"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
        json.dump(config, stream)
    check_profile(root, original, path.read_bytes())
    return path


def check_profile(root, original, saved):
    # Independent comparison of the two documents, allowing exactly the
    # storage target selection and turning off the desktop HTTP listener.
    before, after = json.loads(original), json.loads(saved)
    expected = {"desktop": {"http_enabled": False}, "storage": {
        "backend": "obrain", "obrain_path": str(root / "obrain"), "obrain_create": False}}
    for section, edits in expected.items():
        old = before.setdefault(section, {})
        new = after.get(section)
        require(isinstance(old, dict) and isinstance(new, dict), "missing profile section")
        for field, value in edits.items():
            require(type(new.get(field)) is type(value) and new[field] == value, "wrong local profile")
            old.pop(field, None)
            del new[field]
    require(json.dumps(before, sort_keys=True) == json.dumps(after, sort_keys=True),
            "unrelated profile fields changed")


def account_id(read, expected=None):
    # The v0.0.21 password account is configured locally, not an OIDC user.
    # Do not log account data or propagate a request error containing a body.
    try:
        account = read("/auth/me")
        identifier = UUID(account["id"])
    except Exception:
        raise AssertionError("desktop account unavailable or malformed") from None
    require(identifier.int != 0 and account.get("email") == po.COMPTE["email"]
            and account.get("is_root") is True, "unexpected desktop account")
    require(expected is None or identifier == expected, "desktop account identifier changed")
    return identifier


def populate(root, app, pair, old_port):
    origin = f"http://{LOCAL}:{old_port}"
    # Require the old engine to resolve the same endpoints from the profile.
    env = dict(environment(root), MEILISEARCH_KEY=pair["MEILISEARCH_KEY"])
    with process(root, "historical", [executable(app, True)], env) as old:
        ready(old, origin, "v0.0.21 desktop", desktop=True)
        po.JETON.clear()
        code, result, _ = po.envoyer("POST", origin + "/auth/login", po.COMPTE, 30, po.JSON)
        require(code == 200 and result["token"], "v0.0.21 desktop login failed")
        po.JETON["authorization"] = "Bearer " + result["token"]

        def read(path, method="GET", body=None, *, missing=False):
            status, data, _ = po.demander(method, origin + path, body, delai=60)
            require(status == 404 if missing else 200 <= status < 300, f"v0.0.21: {method} {path}: {status}")
            return data

        identifier = account_id(read)
        state = up.seed(read, root, VERSION)
        up.verify(read, state, "historical-desktop")
        return state, identifier


def reference(read, state):
    page = read(up.NOTES + "?workspace_slug=upgrade&limit=50&offset=0&snapshot=true")
    ids = [row["id"] for row in page["items"]]
    require(len(ids) == len(state["notes"]) and set(ids) == state["notes"].keys(), "incomplete reference")
    rows = []
    for uid in ids:
        title, *preview = state["notes"][uid]["content"].splitlines()
        rows.append({"id": uid, "title": title, "preview": " ".join(preview)})
    return rows


def linked_notes(state):
    # Both samples were written with the same three links, on different stores.
    # Take the UUIDs from the write manifest, never from the page being checked.
    ids = [state["search"][key] for key in ("orchiddepot", "orchidretour")]
    targets = {kind: state[kind] for kind in ("project", "plan", "task")}
    expected = sorted(targets.items())
    require(len(set(ids)) == 2, "expected two distinct notes")
    for uid in ids:
        actual = sorted((a["entity_type"], a["entity_id"]) for a in state["anchors"][uid])
        require(uid in state["notes"] and actual == expected, "incomplete note fixture")
    return dict(targets, decision=state["decision"], notes=ids)


def anchor_labels():
    # The row's Fact shows kind_of() from ui/things.rs, not the wire token.
    # Read the expected labels independently of the installed app and its DOM.
    labels = {}
    for path in (Path(__file__).resolve().parents[2] / "front/texts").glob("*.json"):
        words = json.loads(path.read_text(encoding="utf-8"))
        labels[path.stem] = {"project": words["nomenclature.projects.singular"],
                             "plan": words["forms.entityType.plan"], "task": words["forms.entityType.task"]}
    return labels


def exercise(root, app, config, notes, links, old_port, phase):
    fixture = {"phase": phase, "credentials": po.COMPTE, "notes": notes, "links": links,
               "anchorLabels": anchor_labels(), "preferences": {
        "port": old_port, "http_enabled": False, "auto_update_app": False, "auto_update_cli": False,
        "custom_cli": False, "custom_path": True}}
    env = dict(environment(root) | ISOLATED, PO_LEPTOS_DESKTOP_CONFIG=str(config),
               PO_MACOS_FIXTURE=json.dumps(fixture))
    with process(root, phase, [executable(app, False)], env) as child:
        status = child.wait(timeout=200)
    log = (root / f"{phase}.log").read_text(errors="replace").splitlines()
    # Do not dump the process log, the profile or the generated credentials.
    for line in log:
        if line.startswith("WKWebView: "):
            print(line, flush=True)
    require(status == 0 and "WKWebView: migration verified via IPC" in log, f"{phase}: native probe failed ({status})")
    record(phase, engine="obrain", webview="WKWebView", notes=len(notes), transport="ipc", http=False,
           linked_notes=len(links["notes"]), plan_task_decision=True)


def require_isolated(root):
    # HOME does not isolate a macOS login keychain. The legacy app is only
    # launched on a disposable hosted machine. Keep the candidate's distinct ID.
    require(sys.platform == "darwin" and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"
            and os.environ.get("GITHUB_ACTIONS") == "true", "use a fresh hosted macOS runner")
    require(root.resolve() == root and root.parent == Path("/tmp").resolve()
            and root.name.startswith("po-mac-") and root.is_dir()
            and not any(root.iterdir()), "expected an empty temporary desktop sandbox")


def run(root, artifacts):
    require_isolated(root)
    for directory in ("home", "tmp", "Applications", "project"):
        (root / directory).mkdir()
    (root / ".env").touch()
    target = root / "Applications" / NAME
    subprocess.run(["ditto", artifacts / "previous" / NAME, target], check=True)
    candidate = artifacts / "candidate"
    cli = candidate / "orchestrator"
    with databases(root, artifacts) as pair:
        historical = legacy_profile(root, pair)
        original = historical.read_bytes()
        old_port = json.loads(original)["server"]["port"]
        state, identifier = populate(root, target, pair, old_port)
        require(historical.read_bytes() == original, "legacy settings changed")
        config = candidate_profile(root, original)
        saved = config.read_bytes()
        # The CLI must resolve the same isolated home and temporary files as the WebView.
        profile_env = environment(root)
        with up.server(root, "migrate", cli, pair | profile_env, backend="obrain", source="default") as read:
            account_id(read, identifier)
            up.verify(read, state, "migrated", snapshot=True)
            up.change(read, state)
            up.verify(read, state, "obrain-writes", snapshot=True)
            notes = reference(read, state)
            links = linked_notes(state)

    # Both external services have stopped. Keep the old bundle and its
    # configuration intact. Relaunch the replacement from the same app path.
    target.rename(root / "previous.app")
    bundle, = candidate.glob("*.app")
    subprocess.run(["ditto", bundle, target], check=True)
    verify_bundle(target, json.loads((candidate / "resources.json").read_text()))
    for phase in ("write", "reopen"):
        exercise(root, target, config, notes, links, old_port, phase)
        require(historical.read_bytes() == original and config.read_bytes() == saved, "settings changed")
    with up.server(root, "persisted", cli, ISOLATED | profile_env, backend="obrain") as read:
        account_id(read, identifier)
        up.verify(read, state, "persisted", snapshot=True)
        require(read("/api/workspaces/native-desktop")["name"] == "Native desktop", "native write lost")
    require(historical.read_bytes() == original and config.read_bytes() == saved, "settings changed")
    record("desktop-upgrade", version=VERSION, native_write=True,
           historical_profile_preserved=True, password_account_id_preserved=True)


if __name__ == "__main__":
    require(sys.platform == "darwin" and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted",
            "use a fresh hosted macOS runner")
    # Under /private/var/folders/... the engine's TMPDIR/po-mcp-.../po-mcp.sock
    # can exceed the 100-byte Unix socket limit enforced by both versions.
    with tempfile.TemporaryDirectory(prefix="po-mac-", dir="/tmp") as work:
        run(Path(work).resolve(), Path(os.environ["RUNNER_TEMP"]).resolve())
