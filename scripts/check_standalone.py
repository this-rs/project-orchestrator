#!/usr/bin/env python3
"""Verify the standalone test package from build-obrain-leptos.sh. Never execute an archive."""
import argparse
import hashlib
from html import unescape
from html.parser import HTMLParser
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from urllib.parse import unquote, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desktop.leptos.build import GLUE, WASM, REPO, digest, inventory, require

LAUNCHER = REPO / "scripts/serve-leptos"
PROGRAMS = {"orchestrator", "mcp_server", LAUNCHER.name}
LICENSES = {"LICENSE", "LICENSE-EE", "LICENSE-MIT"}
CSS = re.compile(r"po(?:-[0-9a-f]+)?\.css")
TYPES = re.compile(r"po[-_]front(?:_bg\.wasm)?\.d\.ts")
LEGACY = re.compile(r"""(?:^|[/\s"'\x60(])(?:assets/|index\.html|index-[\w-]+\.js)|"""
                    r"react-dom|react/jsx-runtime|__REACT_DEVTOOLS_GLOBAL_HOOK__", re.I)


def check_text(text):
    decoded = unquote(unescape(text)).replace(r"\/", "/")
    require(not LEGACY.search(decoded), "legacy SPA reference or bundle")


class Entry(HTMLParser):
    def __init__(self, resources):
        super().__init__()
        self.resources = resources
        self.modules = 0

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        require(tag not in {"base", "iframe", "embed", "object"} and
                values.get("http-equiv", "").lower() != "refresh", "unexpected document entry")
        if tag == "script":
            self.modules += 1
            require(values.get("type") == "module", "unexpected bootstrap script")
        for key, value in attrs:
            if key in {"href", "src"}:
                require(value in self.resources, f"unpackaged resource {value}")
            require(key != "srcset" and not key.startswith("on"), f"unexpected attribute {key}")


def web_files(dist):
    # Reuse the desktop inventory and the same Trunk names. The standalone
    # server has neither the desktop's index alias nor its native transport.
    files = inventory(dist)
    require(all(p.startswith("next/") for p in files), "unexpected root frontend")
    web = dist / "next"
    static = {"favicon.ico": digest(REPO / "front/assets/favicon.ico"),
              "logo-192.png": digest(REPO / "front/assets/logo-192.png")}
    for label, src in (("fonts", "front/assets/fonts"), ("texts", "front/texts")):
        static.update({f"{label}/{p}": sha for p, sha in inventory(REPO / src).items()})
    for name, sha in static.items():
        require(files.get("next/" + name) == sha, f"missing or changed {name}")
    names = {p.removeprefix("next/") for p in files}
    outputs = names - set(static) - {"index.html"}
    require("index.html" in names, "missing Leptos entry")
    require(all(any(rule.fullmatch(p) for rule in (GLUE, WASM, CSS, TYPES)) for p in outputs),
            "unexpected file in next/")
    for rule in (GLUE, WASM, CSS):
        require(sum(bool(rule.fullmatch(p)) for p in outputs) == 1, f"expected one {rule.pattern}")
    js = next(p for p in outputs if GLUE.fullmatch(p))
    wasm = next(p for p in outputs if WASM.fullmatch(p))
    html = (web / "index.html").read_text()
    check_text(html)
    entry = Entry({"/next/" + p for p in names})
    entry.feed(html)
    entry.close()
    require(entry.modules == 1 and "/next/" + js in html, "wrong module entry")
    glue = (web / js).read_text()
    check_text(glue)
    check_text((web / next(p for p in outputs if CSS.fullmatch(p))).read_text())
    require("WebAssembly" in glue and "__wbindgen" in glue, "missing wasm-bindgen loader")
    with (web / wasm).open("rb") as stream:
        require(stream.read(8) == b"\x00asm\x01\x00\x00\x00", "wrong WebAssembly header")
    return files


def candidate(root):
    require(root.is_dir() and not root.is_symlink(), "expected a real candidate directory")
    require({p.name for p in root.iterdir()} == PROGRAMS | LICENSES | {"dist"}, "unexpected package layout")
    for path in root.rglob("*"):
        require(not path.is_symlink() and (path.is_file() or path.is_dir()), f"non-regular entry {path}")
    files = {"dist/" + name: sha for name, sha in web_files(root / "dist").items()}
    for name in PROGRAMS | LICENSES:
        path = root / name
        require(path.is_file() and path.stat().st_size, f"missing {name}")
        files[name] = digest(path)
        if name in PROGRAMS:
            require(os.access(path, os.X_OK), f"missing execution bit on {name}")
        else:
            require(files[name] == digest(REPO / name), f"wrong license {name}")
    require(files[LAUNCHER.name] == digest(LAUNCHER), "unexpected standalone launcher")
    return files


def archive(root, path, files, pack=False):
    require(root.resolve() not in path.resolve().parents, "put the archive outside the candidate")
    if pack:
        with tarfile.open(path, "x:gz", compresslevel=1) as bundle:
            for name in sorted(files):
                bundle.add(root / name, arcname=name, recursive=False)
    require(path.is_file() and not path.is_symlink(), "expected a regular archive")
    seen = set()
    with tarfile.open(path, "r:gz", ignore_zeros=True) as bundle:
        for member in bundle:
            name = member.name
            require(name in files and name not in seen, f"unexpected or duplicate archive entry {name}")
            require(member.isfile() and member.size == (root / name).stat().st_size, f"wrong type or size {name}")
            if name in PROGRAMS:
                require(member.mode & 0o111, f"non-executable program {name}")
            with bundle.extractfile(member) as stream:
                require(hashlib.file_digest(stream, "sha256").hexdigest() == files[name], f"changed bytes {name}")
            seen.add(name)
    require(seen == set(files), f"missing archive entries {sorted(set(files) - seen)}")


def served(url, files):
    origin = urlsplit(url)
    require(origin.scheme == "http" and origin.hostname == "127.0.0.1" and origin.port,
            "only a local test launcher is supported")
    with_http = HTTPConnection(origin.hostname, origin.port, timeout=30)
    try:
        def get(path, status):
            with_http.request("GET", path, headers={"Accept-Encoding": "identity"})
            reply = with_http.getresponse()
            require(reply.status == status, f"GET {path}: {reply.status}")
            return reply

        mode = get("/next/po-mode.json", 200)
        require(json.loads(mode.read()).get("leptos_only") is True, "not in standalone mode")
        for path in ("/", "/index.html", "/next/index.html", "/workspace-selector"):
            reply = get(path, 307)
            require(reply.getheader("Location") == "/next/", f"wrong redirect from {path}")
            reply.read()
        for path in ("/assets/index-old.js", "/next/assets/index-old.js", "/splash.html"):
            get(path, 404).read()
        expected = {"/" + name[5:]: sha for name, sha in files.items() if name.startswith("dist/")}
        index = expected.pop("/next/index.html")
        for path in ("/next/", "/next/workspace/convergence/notes"):
            expected[path] = index
        for path, sha in expected.items():
            reply = get(path, 200)
            require(hashlib.file_digest(reply, "sha256").hexdigest() == sha, f"wrong HTTP bytes {path}")
    finally:
        with_http.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pack", action="store_true", help="create a new archive before verifying")
    parser.add_argument("--served", action="store_true", help="run under e2e/launch.py --leptos-only")
    args = parser.parse_args()
    files = candidate(args.candidate)
    archive(args.candidate, args.archive, files, args.pack)
    if args.served:
        env = os.environ
        require(env.get("PO_ISOLATED_OBRAIN") == env.get("PO_LEPTOS_ONLY") == "1", "expected launch.py")
        restart = Path(env["TMPDIR"]) / "restart"
        require(restart == Path(env["PO_TEST_RESTART"]) and not restart.is_symlink() and
                digest(restart) == digest(REPO / "e2e/launch.py"), "unexpected restart helper")
        served(env["PO_TEST_URL"], files)
        subprocess.run([restart], check=True, timeout=190)
        served(env["PO_TEST_URL"], files)
    print(json.dumps({"archive_sha256": digest(args.archive), "assets_checked_twice": args.served,
                      "files": files}, sort_keys=True))


if __name__ == "__main__":
    main()
