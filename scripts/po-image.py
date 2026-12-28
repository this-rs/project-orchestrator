#!/usr/bin/env python3
"""The private binary adapter for check-obrain-image.sh and e2e/launch.py."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys


def require(condition):
    if not condition:
        raise SystemExit("Expected a disposable Leptos image test profile")


def run():
    work = Path.cwd()
    sandbox = Path(__file__).resolve().parent
    create = os.environ.get("STORAGE_OBRAIN_CREATE")
    require(work.parent == sandbox and work.name.startswith("po-ws-"))
    require(sandbox.name.startswith("po-image.") and os.environ.get("TMPDIR") == str(work))
    require(os.environ.get("STORAGE_BACKEND") == "obrain" and create in {"0", "1"})
    require(os.environ.get("STORAGE_OBRAIN_PATH") == str(work / "base"))
    require(sys.argv[1:3] == ["serve", "--port"] and len(sys.argv) >= 4)
    require(sys.argv[4:] == (["--leptos-only"] if create == "1" else []))
    port = int(sys.argv[3])
    require(1024 <= port <= 65535)
    image = (sandbox / "image.id").read_text().strip()
    require(re.fullmatch(r"sha256:[a-f0-9]{64}", image))
    if create == "1":
        (work / "base").mkdir()
    else:
        require((work / "base/po-obrain-base").is_file())
    mounts = {
        "/profile/config.yaml": work / "config.yaml",
        "/home/po": work / "home",
        "/data": work / "base",
        str(work / "project"): work / "project",
    }
    docker = ["docker", "--config", str(sandbox / "docker"), "--host", "unix:///var/run/docker.sock"]
    options = [
        "--pull=never", "--init", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--user", f"{os.getuid()}:{os.getgid()}",
        "--network=bridge", "--publish", f"127.0.0.1:{port}:{port}",
        "-e", "HOME=/home/po", "-e", "TMPDIR=/home/po",
        "-e", "SERVER_BIND_ADDR=0.0.0.0", "-e", "PO_UPDATE_CHECK=off",
        "-e", "RUST_LOG=info", "-e", "EMBEDDING_PROVIDER=disabled",
        "-e", "STORAGE_BACKEND=obrain", "-e", "STORAGE_OBRAIN_PATH=/data",
        "-e", f"STORAGE_OBRAIN_CREATE={create}",
    ]
    for dest, src in mounts.items():
        require(src.resolve(strict=True) == src and "," not in str(src))
        readonly = ",readonly" if src.is_file() else ""
        options.extend(["--mount", f"type=bind,src={src},dst={dest}{readonly}"])

    def output(*args):
        return subprocess.check_output([*docker, *args], text=True).strip()

    cid = output("create", *options, image, *sys.argv[1:])
    try:
        # Check the effective mounts at BOTH starts before running any code.
        actual = json.loads(output("inspect", "--format", "{{json .Mounts}}", cid))
        require(len(actual) == len(mounts))
        for mount in actual:
            target = mount["Destination"]
            require(mount["Type"] == "bind" and mounts.get(target) == Path(mount["Source"]))
            require(target != "/app" and not target.startswith("/app/"))
        requested = False

        def stop(*_):
            nonlocal requested
            requested = True
            subprocess.run([*docker, "kill", "--signal=TERM", cid], check=False, stdout=subprocess.DEVNULL)

        signal.signal(signal.SIGTERM, stop)
        result = subprocess.run([*docker, "start", "--attach", cid])
        if requested and result.returncode == 143:
            return 0
        return result.returncode
    finally:
        subprocess.run([*docker, "rm", "--force", cid], check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    sys.exit(run())
