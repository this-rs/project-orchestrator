#!/usr/bin/env python3
"""Real PO + Obrain in a temporary directory, based on the notes fixture in #1610.

Run from the PO checkout after building both clients and the native server.
Only synthetic data and throwaway processes are used. No service is contacted
except the local executable spawned here.
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HOST = "127.0.0.1"
SLUG = "forms-proof"
PROJECTS = ["this", "this-harness", "obrain", "llama-obrain"]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "tests/parite"))
import serveur_po as po  # noqa: E402


def parse_args(parser):
    parser.add_argument("--binary", type=Path, default=ROOT / "target/debug/orchestrator")
    parser.add_argument("--react", type=Path, default=ROOT / "react",
                        help="independent React checkout containing dist/index.html")
    parser.add_argument("--next", type=Path, default=ROOT / "dist/next",
                        help="built Leptos directory containing index.html")
    args = parser.parse_args()
    args.binary, args.react, args.next = (p.resolve() for p in (args.binary, args.react, args.next))
    for file in (args.binary, args.react / "dist/index.html", args.next / "index.html"):
        if not file.is_file():
            parser.error(f"missing test input {file}")
    # Prevent git from attributing a directory without a checkout to the parent repository.
    if not (args.react / ".git").exists() or args.react == ROOT:
        parser.error("--react requires a separate Git checkout")
    return args


def mount_clients(dist, react, leptos):
    """Assemble two disjoint roots under the throwaway server directory only."""
    if (react / "index.html").read_bytes() == (leptos / "index.html").read_bytes():
        raise ValueError("the two browser entry points are identical")
    dist.mkdir()
    for asset in react.iterdir():
        if asset.name != "next":
            (dist / asset.name).symlink_to(asset)
    (dist / "next").symlink_to(leptos)


def check_clients(url, dist):
    with urlopen(url + "/next/po-mode.json", timeout=5) as response:
        if json.load(response) != {"leptos_only": False}:
            raise RuntimeError("expected both clients on this test server")
    for prefix, section in (("", "plans"), ("next/", "plans"),
                            ("", "skills"), ("next/", "skills/manage")):
        route = f"/{prefix}workspace/{SLUG}/{section}"
        with urlopen(url + route, timeout=5) as response:
            if response.geturl() != url + route or response.read() != (dist / prefix / "index.html").read_bytes():
                raise RuntimeError(f"wrong frontend at {route}")


def stop(server, mode="term"):
    if server.poll() is not None:
        raise RuntimeError(f"server exited prematurely ({server.returncode})")
    if mode == "kill":
        server.kill()
    else:
        server.terminate()
    try:
        code = server.wait(timeout=45)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
        raise
    if code not in ((-signal.SIGKILL,) if mode == "kill" else (0, -signal.SIGTERM)):
        raise RuntimeError(f"unexpected stop code {code} for {mode}")
    return code


def run(work, mode, core_only, *, assets, skills_only=False, with_import=False):
    if skills_only and (not core_only or os.environ.get("PO_TEST_SKILLS") != "1"):
        raise ValueError("the isolated skills suite requires PO_TEST_SKILLS=1")
    if with_import and not skills_only:
        raise ValueError("skill import is confined to the skills suite")
    po.COMPTE["password"] = secrets.token_hex(16)
    po.JETON.clear()
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    url = f"http://{HOST}:{port}"
    home, dist, base = work / "home", work / "dist", work / "base"
    home.mkdir()
    mount_clients(dist, assets.react / "dist", assets.next)
    (work / ".env").touch()
    (work / "config.yaml").write_text(f"""
setup_completed: true
server:
  bind_addr: "{HOST}"
  port: {port}
  serve_frontend: true
  frontend_path: "./dist"
auth:
  jwt_secret: "{secrets.token_hex(32)}"
  root_account:
    email: "{po.COMPTE['email']}"
    name: Banc
    password_hash: "{po.COMPTE['password']}"
""")
    server_env = {
        "PATH": os.environ["PATH"], "HOME": str(home), "TMPDIR": str(work),
        "STORAGE_BACKEND": "obrain", "STORAGE_OBRAIN_PATH": str(base),
        "PO_UPDATE_CHECK": "off", "RUST_LOG": "info", "EMBEDDING_PROVIDER": "disabled",
    }

    def request(method, path, body=None):
        code, result, _ = po.demander(method, url + path, body, delai=60)
        if not 200 <= code < 300:
            raise RuntimeError(f"{method} {path}: {code}")
        return result

    report = {"mode": mode, "servers": [], "phases": []}
    projects = []
    for phase in ("write", "read-and-clear", "read-deleted"):
        create = phase == "write"
        log = work / f"{phase}.log"
        with log.open("wb") as out:
            server = subprocess.Popen(
                [assets.binary, "serve", "--frontend-path", str(dist), "--port", str(port)],
                cwd=work, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                env={**server_env, "STORAGE_OBRAIN_CREATE": "1" if create else "0"})
        try:
            deadline = time.monotonic() + 120
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(.15)
            else:
                raise RuntimeError(f"native PO startup failed ({server.poll()})")
            if "storage backend: obrain" not in log.read_text(errors="replace"):
                raise RuntimeError("no native Obrain startup evidence")
            for entry in ("po-obrain-base", "substrate.meta"):
                if not (base / entry).is_file():
                    raise RuntimeError(f"missing Obrain base file {entry}")
            if not request("GET", "/auth/providers")["auth_required"]:
                raise RuntimeError("expected authenticated API")
            check_clients(url, dist)
            if create:
                for slug in PROJECTS:
                    path = work / slug
                    path.mkdir()
                    if not core_only and slug in PROJECTS[:2]:
                        # #25 needs a real File node. Only these two synthetic
                        # sources are visible to the isolated project indexer.
                        (path / "src").mkdir()
                        (path / "src" / "lib.rs").write_text("pub fn sample() -> u32 { 42 }\n")
                    name = f"Form {slug}"
                    created = request("POST", "/api/projects", {
                        "name": name, "slug": slug, "root_path": str(path)})
                    projects.append({"id": created["id"], "name": name, "slug": slug})
                for slug in ([] if core_only else PROJECTS[:2]):
                    project = f"/api/projects/{slug}"
                    sync = request("POST", project + "/sync?force=true", {})
                    if sync.get("status") == "running":
                        limit = time.monotonic() + 120
                        while not request("GET", project).get("last_synced"):
                            if time.monotonic() > limit:
                                raise RuntimeError(f"index did not finish for {slug}")
                            time.sleep(.5)
                    elif sync.get("errors") != 0 or sync.get("files_synced", 0) < 1:
                        raise RuntimeError(f"file index unavailable for {slug}")
                request("POST", "/api/workspaces", {"name": "Forms Proof", "slug": SLUG})
                for project in projects:
                    request("POST", f"/api/workspaces/{SLUG}/projects", {"project_id": project["id"]})
            ids = sorted(p["id"] for p in request("GET", f"/api/workspaces/{SLUG}/projects"))
            if ids != sorted(p["id"] for p in projects):
                raise RuntimeError("workspace changed or disappeared on restart")
            print(f"{mode}/{phase}: pid={server.pid}, backend=obrain create={create}",
                  file=sys.stderr, flush=True)
            browser_env = {key: os.environ[key] for key in
                           ("PATH", "HOME", "LANG", "NODE_PATH", "PO_CHROMIUM", "PLAYWRIGHT_BROWSERS_PATH")
                           if key in os.environ}
            env = dict(browser_env, PO_TEST_URL=url, PO_TEST_WORKSPACE=SLUG,
                       PO_TEST_PROJECTS=json.dumps(projects), PO_ISOLATED_OBRAIN="1",
                       PO_TEST_EMAIL=po.COMPTE["email"], PO_TEST_PASSWORD=po.COMPTE["password"],
                       PO_PROOF_DIR=str(work), TMPDIR=str(work), PO_CORE_ONLY=str(int(core_only)))
            if not core_only and os.environ.get("PO_TEST_SPACES") == "1":
                env["PO_TEST_SPACES"] = "1"
            if skills_only:
                env.update(PO_TEST_SKILLS="1", PO_SKILL_IMPORT=str(int(with_import)))
            # Each phase creates a new browser and performs a new login. No page,
            # service worker, credentials or application cache survives a restart.
            browser_script = "skills.cjs" if skills_only else "forms.cjs"
            suite = subprocess.run(
                ["node", HERE / browser_script, phase], env=env, check=True,
                stdout=subprocess.PIPE, text=True, timeout=540)
            result = json.loads(suite.stdout)
            if skills_only:
                complete = (result.get("checked_skills") == (4 if with_import and not create else 2)
                            and result.get("with_import") is with_import)
            else:
                complete = result.get("checked_tasks") == 4
            if result["phase"] != phase or not complete:
                raise RuntimeError("incomplete browser proof")
            if "PO_TEST_SPACES" in env and not result.get("spaces"):
                raise RuntimeError("missing workspace browser proof")
            report["phases"].append(result)
        finally:
            code = stop(server, mode if phase != "read-deleted" else "term")
            report["servers"].append({"pid": server.pid, "create": create, "exit": code})
    if len({s["pid"] for s in report["servers"]}) != 3:
        raise RuntimeError("not three distinct processes")
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--core-only", action="store_true")
    args = parse_args(parser)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    runs = []
    for scenario in ("term", "kill"):
        with tempfile.TemporaryDirectory(prefix="po-form-") as directory:
            runs.append(run(Path(directory).resolve(), scenario, args.core_only, assets=args))
    print(json.dumps({"backend": "obrain", "runs": runs, "skipped": [],
                      "run_id": os.environ.get("GITHUB_RUN_ID"),
                      "po_sha": subprocess.check_output(
                          ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
                      "react_sha": subprocess.check_output(
                          ["git", "-C", args.react, "rev-parse", "HEAD"], text=True).strip()},
                     indent=2))
