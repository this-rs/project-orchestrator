#!/usr/bin/env python3
"""Check packaging inputs without a GTK/macOS SDK. Supply a real Trunk dist/next."""
import argparse
import json
from pathlib import Path
import tempfile

from build import COMMANDS, check_dist, prepare, require


def check(source):
    with tempfile.TemporaryDirectory() as work:
        desktop = Path(work) / "desktop"
        expected = prepare(source, desktop, "deb")
        app, dist = desktop / "src-tauri", desktop / "dist"
        config = json.loads((app / "tauri.conf.json").read_text())
        require(config["build"] == {"frontendDist": "../dist"}, "unexpected dev URL or entry point")
        require(config["bundle"]["resources"].get("../dist/") == "dist/", "wrong backend resources")
        permissions = json.loads((app / "capabilities/leptos.json").read_text())
        require("remote" not in permissions and permissions["windows"] == ["main"], "unexpected IPC grant")
        require(permissions["permissions"] == ["allow-" + k.replace("_", "-") for k in COMMANDS],
                "unexpected commands")
        require(check_dist(dist) == expected, "unstable assembly")
        for extra in ("assets/old-index.js", "next/index-legacy.js", "splash.html"):
            path = dist / extra
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("stale")
            try:
                check_dist(dist)
            except ValueError:
                path.unlink()
            else:
                raise ValueError(f"packaging admitted {extra}")
        print(f"Checked {len(expected)} assets, entry points, ACL and 3 rejected stale files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("next_dir", type=Path)
    check(parser.parse_args().next_dir)
