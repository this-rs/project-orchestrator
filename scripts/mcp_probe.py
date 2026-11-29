#!/usr/bin/env python3
"""Probe only the packaged PO sidecar using the actual session's private MCP config."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import selectors
import stat
import subprocess
import tempfile
import time


LIMIT = 1024 * 1024
NATIVE_LOG = b"MCP server in native relay mode (private channel, no HTTP)"
HTTP_LOG = b"MCP server in HTTP mode (PO_SERVER_URL)"


class ProbeFailure(Exception):
    """Only fixed diagnostic categories may leave the probe."""


def ensure(valid, category):
    if not valid:
        raise ProbeFailure(category)


def digest(path):
    with path.open("rb") as stream:
        hasher = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(data)
        return hasher.hexdigest()


def read_entry(path, expected_sha):
    file_stat = path.lstat()
    dir_stat = path.parent.lstat()
    ensure(path.is_absolute() and path.name == "mcp-config.json", "config_not_product_secret_file")
    ensure(stat.S_ISREG(file_stat.st_mode) and file_stat.st_uid == os.geteuid()
           and stat.S_IMODE(file_stat.st_mode) == 0o600 and 0 < file_stat.st_size <= LIMIT,
           "config_not_private")
    ensure(stat.S_ISDIR(dir_stat.st_mode) and dir_stat.st_uid == os.geteuid()
           and stat.S_IMODE(dir_stat.st_mode) == 0o700, "config_parent_not_private")
    with path.open("rb") as source:
        entry = json.load(source)["mcpServers"]["project-orchestrator"]
    ensure(entry.get("type", "stdio") == "stdio" and entry.get("args") in (None, []),
           "server_not_packaged_stdio_shape")
    command = Path(entry["command"])
    ensure(command.is_absolute() and command.name == "mcp_server" and command.is_file()
           and os.access(command, os.X_OK), "server_not_absolute_packaged_sidecar")
    ensure(digest(command) == expected_sha, "packaged_sidecar_digest_mismatch")
    env = entry["env"]
    ensure(isinstance(env, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()),
           "invalid_sidecar_env_shape")
    ensure(env.get("PO_MCP_TRANSPORT") == "native" and "PO_SERVER_URL" not in env
           and "PO_JWT_SECRET" not in env and bool(env.get("PO_AUTH_TOKEN"))
           and bool(env.get("PO_SESSION_ID")), "session_not_native_fail_closed")
    endpoint = Path(env.get("PO_MCP_CHANNEL", ""))
    ensure(endpoint.is_absolute() and endpoint.name == "po-mcp.sock", "invalid_native_endpoint_shape")
    sock = endpoint.lstat()
    parent = endpoint.parent.lstat()
    ensure(stat.S_ISSOCK(sock.st_mode) and sock.st_uid == os.geteuid()
           and stat.S_ISDIR(parent.st_mode) and parent.st_uid == os.geteuid()
           and stat.S_IMODE(parent.st_mode) == 0o700, "native_endpoint_not_private_socket")
    return command, env


class Stdio:
    def __init__(self, proc):
        self.proc = proc
        self.deadline = time.monotonic() + 15
        self.select = selectors.DefaultSelector()
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.select.register(proc.stdout, selectors.EVENT_READ, self.stdout)
        self.select.register(proc.stderr, selectors.EVENT_READ, self.stderr)

    def close(self):
        self.select.close()

    def ready(self, timeout):
        ready = self.select.select(timeout=timeout)
        for key, _ in ready:
            data = os.read(key.fd, 65536)
            if not data:
                self.select.unregister(key.fileobj)
            else:
                key.data.extend(data)
                ensure(len(key.data) <= LIMIT, "sidecar_output_over_limit")
        return bool(ready)

    def send(self, method, params=None, req_id=None):
        frame = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            frame["params"] = params
        if req_id is not None:
            frame["id"] = req_id
        self.proc.stdin.write(json.dumps(frame).encode() + b"\n")
        self.proc.stdin.flush()

    def result(self, req_id):
        while True:
            newline = self.stdout.find(b"\n")
            if newline >= 0:
                line = bytes(self.stdout[:newline])
                del self.stdout[:newline + 1]
                frame = json.loads(line)
                ensure(frame.get("id") == req_id and frame.get("jsonrpc") == "2.0"
                       and "error" not in frame and isinstance(frame.get("result"), dict),
                       "mcp_reply_refused_or_invalid")
                return frame["result"]
            remaining = self.deadline - time.monotonic()
            ensure(remaining > 0 and self.ready(remaining), "mcp_reply_timeout")
            ensure(self.proc.stdout in [key.fileobj for key in self.select.get_map().values()]
                   or bool(self.stdout), "mcp_relay_closed_before_reply")

    def exercise(self):
        self.send("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                  "clientInfo": {"name": "po1343-fixture", "version": "1"}}, 1)
        init = self.result(1)
        ensure(init.get("serverInfo", {}).get("name") == "project-orchestrator", "wrong_mcp_identity")
        self.send("notifications/initialized")
        self.send("tools/list", req_id=2)
        listing = self.result(2)
        ensure(any(t.get("name") == "project" for t in listing.get("tools", [])), "project_tool_unavailable")
        self.send("tools/call", {"name": "project", "arguments": {"action": "list", "limit": 1}}, 3)
        called = self.result(3)
        ensure(called.get("isError") is not True, "project_list_refused")
        text = "\n".join(c.get("text", "") for c in called.get("content", []) if c.get("type") == "text")
        count = re.search(r"^total:\s*([0-9]+)\s*$", text, flags=re.MULTILINE)
        ensure(count is not None and re.search(r"^items:", text, flags=re.MULTILINE), "project_list_not_structured_page")
        while self.select.get_map() and self.ready(0):
            ensure(time.monotonic() < self.deadline, "sidecar_output_not_quiet")
        ensure(NATIVE_LOG in self.stderr and HTTP_LOG not in self.stderr, "native_relay_mode_not_observed")
        return int(count.group(1))


def run_probe(config, expected):
    ensure(platform.system() == "Linux", "linux_proc_required")
    command, env = read_entry(config, expected)
    # Only the product's sidecar entry is inherited, never the host environment.
    child_env = {**env, "PATH": "/usr/bin:/bin", "RUST_LOG": "project_orchestrator=info"}
    with subprocess.Popen([str(command)], env=child_env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        exchange = Stdio(proc)
        try:
            count = exchange.exercise()
            running_exe = Path(f"/proc/{proc.pid}/exe")
            ensure(running_exe.samefile(command) and digest(running_exe) == expected, "running_sidecar_identity_mismatch")
            proc.stdin.close()
            ensure(proc.wait(timeout=4) == 0, "sidecar_did_not_close_cleanly")
            return {"result": "pass", "sidecar_sha256": expected, "config_private": True,
                    "session_transport": "native-unix", "http_fallback_configured": False,
                    "initialize": "project-orchestrator", "tools_list_project": True,
                    "project_list": "allowed", "project_total": count, "clean_exit": True}
        finally:
            exchange.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def write_evidence(path, result):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix="mcp-proof.", delete=False) as evidence:
        json.dump(result, evidence, sort_keys=True)
        evidence.write("\n")
    os.replace(evidence.name, path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--expected-sha", required=True)
    cli.add_argument("--evidence", required=True, type=Path)
    args = cli.parse_args()
    try:
        ensure(re.fullmatch(r"[0-9a-f]{64}", args.expected_sha) is not None, "invalid_expected_sidecar_hash")
        result = run_probe(args.config, args.expected_sha)
    except ProbeFailure as error:
        result = {"result": "fail", "category": str(error)}
    except Exception:
        # JSON parsing, exec failures and OS errors can quote the original data.
        result = {"result": "fail", "category": "config_or_relay_unavailable"}
    try:
        write_evidence(args.evidence, result)
    except OSError:
        return 2
    return 0 if result["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
