#!/usr/bin/env python3
"""Run the browser suite against a fresh native PO + Obrain, in mixed or Leptos-only mode.

python3 e2e/launch.py node e2e/convergence.cjs
PO_TEST_CHAT=1 python3 e2e/launch.py --leptos-only node e2e/activity.cjs
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from threading import Thread
import time
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
SLUG = "convergence"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--po", type=Path, default=HERE.parent,
                        help="PO checkout including tests/parite")
    parser.add_argument("--binary", type=Path, help="defaults to <po>/target/debug/orchestrator")
    parser.add_argument("--private-log", action="store_true", help="keep server diagnostics inside the temporary profile")
    parser.add_argument("--leptos-only", action="store_true", help="serve only the Trunk distribution")
    parser.add_argument("--without-checkout", action="store_true",
                        help="leave the primary project without a source directory for the notes ledger")
    parser.add_argument("--control-project", action="store_true",
                        help="include an unrelated project in the sharing fixture on every boot")
    parser.add_argument("--retire-react", action="store_true",
                        help="replace the temporary mixed mount with Leptos only on the first restart")
    parser.add_argument("--react", type=Path, help="defaults to <po>/../project-orchestrator-frontend/dist")
    parser.add_argument("--next", type=Path, help="defaults to <po>/dist/next")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.retire_react and args.leptos_only:
        parser.error("--retire-react requires an initial mixed mount")
    args.po = args.po.resolve()
    args.react = args.react or args.po.parent / "project-orchestrator-frontend/dist"
    args.next = args.next or args.po / "dist/next"
    args.binary = (args.binary or args.po / "target/debug/orchestrator").resolve()
    if not args.command:
        parser.error("missing browser test command")
    for path in (args.binary, args.po / "tests/parite/serveur_po.py",
                 args.next / "index.html", *([] if args.leptos_only else [args.react / "index.html"])):
        if not path.is_file():
            parser.error(f"missing {path}")
    return args


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise


def primary_project(directory, without_checkout):
    # A checkout starts skill detection alongside maintenance on the next boot.
    # Skill evolution may itself write observations. Only the convergence test
    # needs a closed set of notes. Watch and source tests retain their real path.
    body = {"name": "Ws Proof", "slug": "ws-proof"}
    if not without_checkout:
        body["root_path"] = str(directory)
    return body


def check_no_checkout(record, watch, expected):
    if (record["id"] != expected or record["slug"] != "ws-proof" or
            record["profile"] != "software" or record["root_path"] is not None or
            watch["watched_paths"] != [] or watch["watched_projects"] != []):
        raise RuntimeError("unexpected project or active source in notes fixture")


def check_membership(items, primary, control):
    expected = [primary] if control is None else [primary, control]
    if (not all(expected) or len(set(expected)) != len(expected)
            or sorted(item["id"] for item in items) != sorted(expected)):
        raise RuntimeError("wrong project after workspace read")


def restart_request():
    # The test invokes $PO_TEST_RESTART without arguments. Only the fixture
    # acknowledges this request, after a successful read on the reopened base.
    marker = HERE / "restart.pending"
    marker.touch(exist_ok=False)
    deadline = time.monotonic() + 180
    while marker.exists():
        if (HERE / "restart.failed").exists():
            raise RuntimeError("PO rejected the reopened fixture")
        if time.monotonic() >= deadline:
            raise TimeoutError("PO failed to restart")
        time.sleep(.1)


@contextmanager
def embeddings():
    if os.getenv("PO_TEST_SEMANTIC") != "1":
        yield {"EMBEDDING_PROVIDER": "disabled"}
        return
    # Same deterministic test vectors as parite.sh. The index and queries
    # still run in native Obrain. No model or external service is needed.
    from vecteurs_d_essai import Serveur, Service
    with Serveur((HOST, 0), Service) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield {"EMBEDDING_PROVIDER": "http",
                   "EMBEDDING_URL": f"http://{HOST}:{server.server_port}/v1/embeddings"}
        finally:
            server.shutdown()
            worker.join()


@contextmanager
def chat_provider(work):
    """Only the model is deterministic. The PO APIs, events and storage are real."""
    if os.getenv("PO_TEST_CHAT") != "1":
        yield {}
        return

    from http.server import ThreadingHTTPServer
    import modele_d_essai as model

    # Keep the existing provider's capability probes. For the transcript
    # itself answer in text only, so no tool or permission is needed.
    tool, turn = model.outil, model.tour
    prompt, late = "StopThisTurn" + secrets.token_hex(8), "LateReply" + secrets.token_hex(8)
    release = work / "chat-release"

    def when_required(request):
        if isinstance(request.get("tool_choice"), dict) or len(request.get("tools") or []) == 1:
            return tool(request)
        return None, None

    def controlled_turn(request):
        last = (request.get("messages") or [{}])[-1]
        if request.get("stream") and prompt in str(last.get("content")):
            return [{"role": "assistant", "content": late}], "stop"
        return turn(request)

    class ControlledModel(model.Service):
        def repondre(self, corps, genre="application/json"):
            if late.encode() not in corps:
                return super().repondre(corps, genre)
            # Open the real stream, withholding its first token until the
            # browser has verified the terminal event in PO's history.
            self.send_response(200)
            self.send_header("content-type", genre)
            self.send_header("content-length", str(len(corps)))
            self.end_headers()
            (work / "chat-held").touch(exist_ok=False)
            deadline = time.monotonic() + 120
            while not release.exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError("test never released the held turn")
                time.sleep(.05)
            try:
                self.wfile.write(corps)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # The cancelled client may already have closed the stream.
            (work / "chat-released").touch(exist_ok=False)

    with ThreadingHTTPServer((HOST, 0), ControlledModel) as server:
        model.outil, model.tour = when_required, controlled_turn
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield {"PO_TEST_CHAT_ORIGIN": f"http://{HOST}:{server.server_port}",
                   "PO_TEST_CHAT_ANSWER": model.REPONSE,
                   "PO_TEST_CHAT_HOLD": prompt, "PO_TEST_CHAT_LATE": late}
        finally:
            release.touch()
            server.shutdown()
            worker.join()
            model.outil, model.tour = tool, turn


def run(args, work, embedding_env, chat_env):
    # Use the same REST client, account shape and config as tests/parite/parite.sh.
    import serveur_po as po
    po.COMPTE["password"] = secrets.token_hex(16)
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    url = f"http://{HOST}:{port}"
    home, project, dist = work / "home", work / "project", work / "dist"
    for folder in (home, project, dist):
        folder.mkdir()
    if not args.leptos_only:
        for asset in args.react.resolve().iterdir():
            if asset.name != "next":
                (dist / asset.name).symlink_to(asset)
    (dist / "next").symlink_to(args.next.resolve())
    (work / ".env").touch()  # do not import a developer's .env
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
    # Only the temporary server sees this HOME and base. Do not inherit auth,
    # storage, migration, or binding overrides from a developer's environment.
    server_env = {
        "PATH": os.environ["PATH"], "HOME": str(home), "TMPDIR": str(work),
        "STORAGE_BACKEND": "obrain", "STORAGE_OBRAIN_PATH": str(work / "base"),
        "PO_UPDATE_CHECK": "off", "RUST_LOG": "info", **embedding_env,
    }
    log = work / "po.log"

    def request(method, path, body=None):
        code, result, _ = po.demander(method, url + path, body, delai=30)
        if not 200 <= code < 300:
            raise RuntimeError(f"{method} {path}: {code} {str(result)[:300]}")
        return result

    def start(create):
        # Exercise maintenance on notes written before a vector provider was
        # configured. Only restarts receive the loopback test provider.
        boot_env = server_env
        if create and os.getenv("PO_TEST_DELAY_EMBEDDINGS") == "1":
            if os.getenv("PO_TEST_SEMANTIC") != "1":
                raise ValueError("delayed embeddings require the test vector service")
            boot_env = {**server_env, "EMBEDDING_PROVIDER": "disabled"}
            boot_env.pop("EMBEDDING_URL", None)
        with log.open("wb") as out:
            command = [args.binary, "serve", "--port", str(port)]
            if args.leptos_only and create:
                command.append("--leptos-only")
            # After restart the package alone must select Leptos.
            server = subprocess.Popen(
                command, cwd=work, stdout=out,
                stderr=subprocess.STDOUT, start_new_session=True,
                env={**boot_env, "STORAGE_OBRAIN_CREATE": "1" if create else "0"})
        try:
            deadline = time.monotonic() + 120
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "/health", timeout=1):
                        break
                except OSError:
                    time.sleep(.15)
            else:
                raise RuntimeError(f"PO startup failed or timed out ({server.poll()})")
            if "storage backend: obrain" not in log.read_text(errors="replace"):
                raise RuntimeError("no native Obrain startup evidence")
            for entry in ("po-obrain-base", "substrate.meta"):
                if not (work / "base" / entry).is_file():
                    raise RuntimeError(f"missing Obrain base file {entry}")
            if not request("GET", "/auth/providers")["auth_required"]:
                raise RuntimeError("expected authenticated API")
            for prefix in ("", "next/"):
                route = f"/{prefix}workspace/{SLUG}/notes"
                with urlopen(url + route, timeout=5) as response:
                    entry = "next" if args.leptos_only else prefix
                    if response.read() != (dist / entry / "index.html").read_bytes():
                        raise RuntimeError(f"wrong frontend at {route}")
            ui = "Leptos only" if args.leptos_only else "React=/ Leptos=/next/"
            print(f"PO pid={server.pid} {url} backend=obrain create={create} "
                  f"auth=on {ui}", file=sys.stderr, flush=True)
            return server
        except BaseException:
            stop(server)
            raise

    def check_project():
        items = request("GET", f"/api/workspaces/{SLUG}/projects")
        check_membership(items, project_id, control_id)
        if args.without_checkout:
            check_no_checkout(request("GET", "/api/projects/ws-proof"), request("GET", "/api/watch"), project_id)

    # Keep the executable and its one-at-a-time handshake in the private
    # temporary directory, even when launch.py itself has no executable bit.
    restart = work / "restart"
    shutil.copyfile(__file__, restart)
    restart.chmod(0o700)
    marker = work / "restart.pending"
    server = start(True)
    try:
        project_id = request("POST", "/api/projects", primary_project(project, args.without_checkout))["id"]
        request("POST", "/api/workspaces", {"name": "Convergence", "slug": SLUG})
        request("POST", f"/api/workspaces/{SLUG}/projects", {"project_id": project_id})
        control_id = None
        if args.control_project:
            control_id = request("POST", "/api/projects", {
                "name": "Control", "slug": "control", "profile": "work"})["id"]
            request("POST", f"/api/workspaces/{SLUG}/projects", {"project_id": control_id})
        check_project()
        env = dict(os.environ, PO_TEST_URL=url, PO_TEST_WORKSPACE=SLUG,
                   PO_TEST_CONTROL_PROJECT=control_id or "", PO_TEST_PROJECT=project_id, PO_ISOLATED_OBRAIN="1",
                   PO_LEPTOS_ONLY=str(int(args.leptos_only)), PO_RETIRE_REACT=str(int(args.retire_react)),
                   PO_TEST_EMAIL=po.COMPTE["email"], PO_TEST_PASSWORD=po.COMPTE["password"],
                   PO_TEST_RESTART=str(restart), TMPDIR=str(work))
        env.update(chat_env)
        suite = subprocess.Popen(args.command, env=env)
        try:
            while suite.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f"PO exited unexpectedly ({server.returncode})")
                time.sleep(.1)
                if marker.exists():
                    stop(server)
                    if server.returncode not in (0, -signal.SIGTERM):
                        raise RuntimeError(f"unexpected stop ({server.returncode})")
                    if args.retire_react and not args.leptos_only:
                        # Keep the original links intact. No external checkout is modified.
                        dist.rename(work / "previous-dist")
                        dist.mkdir()
                        (dist / "next").symlink_to(args.next.resolve())
                        args.leptos_only = True
                    try:
                        server = start(False)
                        check_project()
                    except Exception:
                        # Release the waiting child without acknowledging a
                        # successful restart or masking the first error.
                        (work / "restart.failed").touch()
                        raise
                    marker.unlink()
            return suite.returncode
        finally:
            stop(suite)
    finally:
        stop(server)


def main():
    if len(sys.argv) == 1 and os.getenv("PO_TEST_RESTART") == __file__:
        return restart_request()
    args = parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.po / "tests/parite"))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with (tempfile.TemporaryDirectory(prefix="po-ws-") as directory,
          embeddings() as embedding_env, chat_provider(Path(directory).resolve()) as chat_env):
        work = Path(directory).resolve()
        result = 1
        try:
            result = run(args, work, embedding_env, chat_env)
            return result
        finally:
            log = work / "po.log"
            if result and not args.private_log and log.is_file():
                for line in log.read_text(errors="replace").splitlines()[-25:]:
                    print(line[:500], file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
