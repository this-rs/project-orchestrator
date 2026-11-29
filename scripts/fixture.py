#!/usr/bin/env python3
"""PO A6C264D3: fresh Neo4j/Meili and one replayed Claude Code turn on Linux."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import shutil
import secrets
import shlex
import socket
import subprocess
import tempfile
import time
import uuid


NEO4J = "neo4j:5.26.20-community"
MEILI = "getmeili/meilisearch:v1.34.2"
ANSWER = "PO-1343-FIXTURE-FIRST-TURN-OK"
LABEL = "holdings.ffs.po1343.fixture"


def refuse(message):
    raise SystemExit(message)


def linux():
    if platform.system() != "Linux" or os.environ.get("PO1343_DISPOSABLE_LINUX") != "1":
        refuse("Use an isolated Linux account/runner and set PO1343_DISPOSABLE_LINUX=1 there.")


def write_json(path, value):
    with path.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2)
        f.write("\n")
    path.chmod(0o600)


def docker(state, *args, **options):
    command = ["docker", "--context", state["context"], *args]
    return subprocess.run(command, text=True, **options)


def load(root):
    root = root.resolve(strict=True)
    if not root.name.startswith("po1343-fixture-") or root.parent != Path("/tmp").resolve():
        refuse("Expected the exact /tmp/po1343-fixture-* directory printed by up.")
    return root, json.loads((root / "state.json").read_text())


def clean_containers(state):
    for container in reversed(state["ids"]):
        label = docker(state, "inspect", "-f", f'{{{{index .Config.Labels "{LABEL}"}}}}',
                       container, capture_output=True)
        if label.returncode == 0 and label.stdout.strip() == state["name"]:
            docker(state, "rm", "-fv", container, check=True, stdout=subprocess.DEVNULL)


def scratch_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def published_port(state, container, internal):
    result = docker(state, "port", container, f"{internal}/tcp", check=True, capture_output=True)
    lines = result.stdout.strip().splitlines()
    if len(lines) != 1 or not lines[0].startswith("127.0.0.1:"):
        refuse("Unexpected fixture port publication; expected one IPv4 loopback binding.")
    return int(lines[0].split(":")[-1])


def wait_ready(label, command):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        try:
            if command().returncode == 0:
                return
        except subprocess.TimeoutExpired:
            pass
        time.sleep(2)
    refuse(f"Timed out waiting for {label}")


def write_fake(root, fake, mcp_sidecar_sha=None):
    """Adapt the pinned Nexus fixture in src/chat/agent_e2e_tests.rs:4630."""
    transcript = root / "first-turn.jsonl"
    session = f"po1343-{uuid.uuid4()}"
    model = "claude-sonnet-5"
    lines = [
        {"op": "capture_hooks", "optional": True, "timeout_ms": 3000},
        {"op": "await_stdin", "contains": '"type":"user"', "timeout_ms": 30000},
        {"op": "emit_json", "json": {"type": "system", "subtype": "init", "session_id": session,
            "model": model, "tools": [], "permissionMode": "default", "apiKeySource": "none"}},
        {"op": "emit_json", "json": {"type": "assistant", "message": {"id": "msg_po1343_fixture",
            "type": "message", "role": "assistant", "model": model, "stop_reason": "end_turn",
            "content": [{"type": "text", "text": ANSWER}]}}},
        {"op": "emit_json", "json": {"type": "result", "subtype": "success", "is_error": False,
            "duration_ms": 1, "duration_api_ms": 1, "num_turns": 1, "total_cost_usd": 0.0,
            "session_id": session, "result": ANSWER}},
        {"op": "wait_eof", "optional": True, "timeout_ms": 110000},
    ]
    transcript.write_text("\n".join(map(json.dumps, lines)) + "\n")
    wrapper = root / "bin" / "claude"
    wrapper.parent.mkdir()
    extra = ""
    stdin_record = f"FAKE_CLAUDE_STDIN_OUT={shlex.quote(str(root / 'fake-stdin.jsonl'))} "
    if mcp_sidecar_sha is not None:
        extra = make_probe_hook(root, mcp_sidecar_sha)
        stdin_record = ""
    wrapper.write_text("#!/bin/sh\n" +
        'if [ "${1:-}" = auth ] && [ "${2:-}" = status ]; then\n'
        '  printf \'%s\\n\' \'{"loggedIn":true,"authMethod":"claude.ai","email":"fixture@example.invalid"}\'\n'
        '  exit 0\nfi\n'
        'if [ "${1:-}" = mcp ]; then exit 1; fi\n' + extra +
        f"FAKE_CLAUDE_TRANSCRIPT={shlex.quote(str(transcript))} "
        f"{stdin_record}"
        f"FAKE_CLAUDE_MAX_RUNTIME_MS=120000 exec {shlex.quote(str(fake))} \"$@\"\n")
    wrapper.chmod(0o700)
    return wrapper


def make_probe_hook(root, expected):
    probe = root / "mcp_probe.py"
    shutil.copyfile(Path(__file__).resolve().with_name(probe.name), probe)
    evidence_prefix = shlex.quote(str(root / "mcp-proof"))
    # The child receives only the private config file path, never the CLI's argv.
    # Do not wait: the fake still answers the engine's hooks promptly.
    return (
        'po1343_await_config=0\n'
        'for po1343_arg do\n'
        '  if [ "$po1343_await_config" = 1 ]; then\n'
        '    case "$po1343_arg" in\n'
        f'      /*) /usr/bin/python3 {shlex.quote(str(probe))} --config "$po1343_arg" '
        f'--expected-sha {shlex.quote(expected)} --evidence {evidence_prefix}."$$".json '
        '</dev/null >/dev/null 2>&1 & ;;\n'
        '    esac\n'
        '    break\n'
        '  fi\n'
        '  if [ "$po1343_arg" = --mcp-config ]; then po1343_await_config=1; fi\n'
        'done\n'
    )


def make_config(root, state, wrapper, neo, meili, password, meili_key):
    config = {
        "setup_completed": True, "infra_mode": "external",
        "server": {"port": state["app_port"], "bind_addr": "127.0.0.1",
                   "workspace_path": str(root / "workspace"), "serve_frontend": False},
        "desktop": {"http_enabled": False, "http_bind_addr": "127.0.0.1"},
        "neo4j": {"uri": f"bolt://127.0.0.1:{neo}", "user": "neo4j", "password": password},
        "meilisearch": {"url": f"http://127.0.0.1:{meili}", "key": meili_key},
        "chat": {"provider": "claude-code", "claude_cli_path": str(wrapper),
                 "process_path": f"{wrapper.parent}:/usr/bin:/bin",
                 "default_model": "claude-sonnet-5", "auto_update_app": False,
                 "auto_update_cli": False, "native_turn_timeout_secs": 45},
        "embeddings": {"provider": "disabled"}, "remote_mcp": {"enabled": False},
    }
    cfg_path = root / "config" / "project-orchestrator" / "config.yaml"
    cfg_path.parent.mkdir(parents=True)
    write_json(cfg_path, config)  # JSON is a YAML 1.2 document.
    config["server"]["port"] = state["cli_port"]
    write_json(cfg_path.parent / "cli.yaml", config)


def up(args):
    linux()
    if args.mcp_sidecar_sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", args.mcp_sidecar_sha256):
        refuse("Expected the lowercase SHA-256 of mcp_server extracted from the bundle.")
    fake = args.fake_claude.resolve(strict=True)
    if not fake.is_file() or not os.access(fake, os.X_OK):
        refuse("Need executable Linux fake_claude built at the checkout's Nexus pin.")
    with fake.open("rb") as executable:
        if executable.read(4) != b"\x7fELF":
            refuse("Expected a Linux ELF fake_claude, not a host binary or wrapper.")
    context = {"context": args.docker_context}
    endpoint = docker(context, "context", "inspect", args.docker_context, "--format",
        "{{.Endpoints.docker.Host}}", check=True, capture_output=True).stdout.strip()
    if not endpoint.startswith("unix://"):
        refuse("The disposable Linux runner needs a local Unix-socket Docker context.")
    root = Path(tempfile.mkdtemp(prefix="po1343-fixture-", dir="/tmp"))
    state = {"name": f"po1343-{root.name.rsplit('-', 1)[-1].lower()}",
             "context": args.docker_context, "ids": [], "app_port": scratch_port()}
    state["cli_port"] = scratch_port()
    while state["cli_port"] == state["app_port"]:
        state["cli_port"] = scratch_port()
    state_path = root / "state.json"
    write_json(state_path, state)
    password, meili_key = secrets.token_hex(16), secrets.token_hex(24)
    print(root, flush=True)
    try:
        for name, image, port, envs in [
            ("neo4j", args.neo4j_image, 7687, [f"NEO4J_AUTH=neo4j/{password}",
             'NEO4J_PLUGINS=["apoc"]', "NEO4J_dbms_security_procedures_unrestricted=apoc.*"]),
            ("meili", args.meili_image, 7700, [f"MEILI_MASTER_KEY={meili_key}", "MEILI_NO_ANALYTICS=true"]),
        ]:
            flags = [flag for env in envs for flag in ("--env", env)]
            container = docker(state, "create", "--pull=never", "--name", f"{state['name']}-{name}",
                "--label", f"{LABEL}={state['name']}", "--publish", f"127.0.0.1::{port}",
                *flags, image, check=True, capture_output=True).stdout.strip()
            state["ids"].append(container)
            write_json(state_path, state)
            docker(state, "start", container, check=True, stdout=subprocess.DEVNULL)
        neo, meili = state["ids"]
        neo_port, meili_port = published_port(state, neo, 7687), published_port(state, meili, 7700)
        wait_ready("Neo4j authenticated Bolt", lambda: docker(state, "exec", neo, "cypher-shell",
            "-u", "neo4j", "-p", password, "RETURN 1", timeout=10, capture_output=True))
        docker(state, "exec", neo, "cypher-shell", "-u", "neo4j", "-p", password,
               'MERGE (:__Harnais {name: "ci"})', check=True, capture_output=True)
        wait_ready("Meilisearch", lambda: subprocess.run(["curl", "--noproxy", "*", "-fsS",
            "--max-time", "3", f"http://127.0.0.1:{meili_port}/health"], capture_output=True))
        for name in ("workspace", "runtime", "cache", "data", "state", "logs"):
            (root / name).mkdir()
        make_config(root, state, write_fake(root, fake, args.mcp_sidecar_sha256), neo_port, meili_port, password, meili_key)
        print(f"ready app=127.0.0.1:{state['app_port']} cli=127.0.0.1:{state['cli_port']} expected={ANSWER}")
    except BaseException:
        clean_containers(state)
        raise


def launch(args):
    linux()
    root, _ = load(args.root)
    binary = args.binary.resolve(strict=True)
    env = {name: os.environ[name] for name in ("HOME", "USER", "DISPLAY", "XAUTHORITY", "WAYLAND_DISPLAY",
           "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "GDK_BACKEND", "NO_AT_BRIDGE",
           "ACCESSIBILITY_ENABLED", "LANG", "XDG_CURRENT_DESKTOP") if name in os.environ}
    env.update({"PATH": f"{root / 'bin'}:/usr/bin:/bin", "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_CACHE_HOME": str(root / "cache"), "XDG_DATA_HOME": str(root / "data"),
        "XDG_STATE_HOME": str(root / "state"), "TMPDIR": str(root / "runtime"),
        "LOG_DIR": str(root / "logs"), "APPIMAGE_EXTRACT_AND_RUN": "1"})
    command = [str(binary)]
    if args.mode == "cli":
        env["LD_LIBRARY_PATH"] = str(binary.parent)
        command += ["--config", str(root / "config/project-orchestrator/cli.yaml"), "serve", "--no-frontend"]
    with (root / ".launch.lock").open("w") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (root / f"{args.mode}.log").open("a") as output:
            proc = subprocess.Popen(command, env=env, cwd=root / "workspace", stdout=output, stderr=output)
            print(f"{args.mode} pid={proc.pid} log={output.name}", flush=True)
            try:
                return proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                return proc.wait(timeout=15)


def down(args):
    linux()
    root, state = load(args.root)
    with (root / ".launch.lock").open("w") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        clean_containers(state)
    print(f"Services removed. Retained evidence in {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    start = commands.add_parser("up")
    start.add_argument("--docker-context", required=True)
    start.add_argument("--fake-claude", required=True, type=Path)
    start.add_argument("--mcp-sidecar-sha256")
    start.add_argument("--neo4j-image", default=NEO4J)
    start.add_argument("--meili-image", default=MEILI)
    start.set_defaults(action=up)
    run = commands.add_parser("run")
    run.add_argument("root", type=Path)
    run.add_argument("mode", choices=("app", "cli"))
    run.add_argument("binary", type=Path)
    run.set_defaults(action=launch)
    stop = commands.add_parser("down")
    stop.add_argument("root", type=Path)
    stop.set_defaults(action=down)
    args = parser.parse_args()
    return args.action(args)


if __name__ == "__main__":
    raise SystemExit(main())
