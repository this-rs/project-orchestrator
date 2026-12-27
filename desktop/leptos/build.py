#!/usr/bin/env python3
"""Build a separate unsigned Tauri qualification bundle. Never stage in desktop/dist."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMANDS = ["po_transport", "po_request", "po_ws_open", "po_ws_send", "po_ws_close"]
GLUE = re.compile(r"po[-_]front(?:-[0-9a-f]{12,})?\.js$")
WASM = re.compile(r"po[-_]front(?:-[0-9a-f]{12,})?_bg\.wasm$")
CSS = re.compile(r"(po|chat)(?:-[0-9a-f]+)?\.css")


class Stylesheets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "link" and "stylesheet" in (values.get("rel") or "").lower().split():
            self.links.append(values.get("href"))


def check_stylesheets(names, html):
    """Trunk emits two stylesheets. The chat rules follow the base rules."""
    sheets = {}
    for name in names:
        if match := CSS.fullmatch(name):
            key = match.group(1)
            require(key not in sheets, f"duplicate {key} stylesheet")
            sheets[key] = name
    require(sheets.keys() == {"po", "chat"}, "expected the po and chat stylesheets")
    links = Stylesheets()
    links.feed(html)
    links.close()
    require(links.links == ["/next/" + sheets[key] for key in ("po", "chat")],
            "incorrect stylesheet references")
    return sheets.values()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def inventory(root):
    """Every resource is checked by path and by content, including fonts and texts."""
    require(root.is_dir() and not root.is_symlink(), f"missing real directory {root}")
    entries = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), f"linked asset {path}")
        if path.is_file():
            entries[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return entries


def check_dist(dist):
    files = inventory(dist)
    require(set(p for p in files if not p.startswith("next/")) == {"index.html"},
            "unexpected desktop entry point or assets")
    require((dist / "index.html").read_bytes() == (dist / "next/index.html").read_bytes(),
            "the two entry points differ")
    scripts, wasm = [], []
    for path in files:
        if path in {"index.html", "next/index.html", "next/native.js"}:
            continue
        name = path.removeprefix("next/")
        if GLUE.fullmatch(name):
            scripts.append(name)
        elif WASM.fullmatch(name):
            wasm.append(name)
        elif not CSS.fullmatch(name):
            require(re.fullmatch(r"(?:fonts/[^/]+\.(?:woff2|txt)|texts/[a-z]+\.json|"
                                 r"logo-[0-9]+\.png|favicon\.ico|"
                                 r"po[-_]front(?:_bg\.wasm)?\.d\.ts)", name),
                    f"unexpected asset {name}")
    require(len(scripts) == len(wasm) == 1, "expected one Trunk module and one WASM binary")
    html = (dist / "index.html").read_text()
    check_stylesheets((p.removeprefix("next/") for p in files), html)
    require("/next/" + scripts[0] in html and "/next/native.js" in html and "/assets/" not in html,
            "wrong boot scripts")
    require((dist / "next/native.js").read_bytes() == (HERE / "native.js").read_bytes(),
            "native transport differs")
    with (dist / "next" / wasm[0]).open("rb") as stream:
        require(stream.read(4) == b"\x00asm", "invalid WASM header")
    require("next/texts/en.json" in files, "no translations")
    return files


def prepare(next_dir, desktop, target):
    """Stage only the files generated for this invocation. No Vite output or old splash."""
    if not (desktop / "src-tauri").exists():
        prepare_host(desktop, target)
    inventory(next_dir)
    dist = desktop / "dist"
    shutil.copytree(next_dir, dist / "next")
    index = dist / "next/index.html"
    html = index.read_text()
    require(html.count("<head>") == 1, "Trunk index has no unique head")
    html = html.replace("<head>", '<head><script src="/next/native.js"></script>', 1)
    index.write_text(html)
    shutil.copyfile(index, dist / "index.html")
    shutil.copyfile(HERE / "native.js", dist / "next/native.js")
    return check_dist(dist)


def prepare_host(desktop, target, *, macos_probe=False):
    """Provide the complete native workspace before Trunk resolves po-contract."""
    app = desktop / "src-tauri"
    src = REPO / "desktop/src-tauri"
    (app / "src").mkdir(parents=True)
    (app / "capabilities").mkdir()
    shutil.copytree(src / "icons", app / "icons")
    manifest = (src / "Cargo.toml").read_text()
    require(manifest.count("[features]") == 1, "expected desktop features")
    (app / "Cargo.toml").write_text(manifest.replace("[features]", "[features]\nqualification-probe = []"))
    if macos_probe:
        for name in ("macos_probe.rs", "macos_probe.js"):
            shutil.copyfile(HERE / name, app / "src" / name)
    for name in ("ipc.rs", "ws_bridge.rs"):
        shutil.copyfile(src / "src" / name, app / "src" / name)
    shutil.copyfile(HERE / "main.rs", app / "src/main.rs")
    (app / "build.rs").write_text(
        'fn main() {\n'
        '    println!("cargo:rerun-if-changed=../dist");\n'
        '    let manifest = tauri_build::AppManifest::new().commands(&' + json.dumps(COMMANDS) + ');\n'
        '    tauri_build::try_build(tauri_build::Attributes::new().app_manifest(manifest)).unwrap();\n'
        '}\n')
    write_json(app / "capabilities/leptos.json", {
        "identifier": "leptos", "windows": ["main"],
        "permissions": ["allow-" + command.replace("_", "-") for command in COMMANDS],
    })
    base = json.loads((src / "tauri.conf.json").read_text())
    resources = {"../dist/": "dist/", "../../target/release/mcp_server": "mcp_server"}
    for name in ("LICENSE", "LICENSE-EE", "LICENSE-MIT"):
        resources["../../" + name] = "licenses/" + name
    config = {
        "productName": "Project Orchestrator Leptos",
        "mainBinaryName": "po-leptos-desktop",
        "identifier": "holdings.ffs.project-orchestrator.leptos",
        "version": base["version"],
        "build": {"frontendDist": "../dist"},
        "app": {
            "withGlobalTauri": True, "macOSPrivateApi": True,
            "windows": [{"label": "main", "title": "Project Orchestrator Leptos",
                         "url": "index.html", "width": 1280, "height": 800}],
            "security": {"csp": "default-src 'self'; connect-src 'self' ipc: http://ipc.localhost; "
                        "img-src 'self' data:; style-src 'self' 'unsafe-inline'; font-src 'self' data:; "
                        "script-src 'self' 'wasm-unsafe-eval' 'unsafe-inline'"},
        },
        "bundle": {
            "active": True, "targets": [target], "resources": resources,
            "icon": base["bundle"]["icon"], "license": base["bundle"]["license"],
            "shortDescription": "Project Orchestrator with Leptos and Obrain, qualification build",
        },
    }
    write_json(app / "tauri.conf.json", config)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(package, expected, *, built_here=False):
    with tempfile.TemporaryDirectory() as work:
        if package.suffix == ".deb":
            subprocess.run(["dpkg-deb", "-x", package, work], check=True)
            tree = Path(work)
        elif package.suffix == ".app":
            tree = package / "Contents/Resources"
        else:
            raise ValueError("expected .deb or .app")
        indexes = list(tree.rglob("dist/next/index.html"))
        require(len(indexes) == 1, "no unique Leptos distribution in the package")
        dist = indexes[0].parents[1]
        files = check_dist(dist)
        require(files == expected["frontend"], "packaged assets differ from the build")
        mcp = dist.parent / "mcp_server"
        program = (tree / "usr/bin" if package.suffix == ".deb" else tree.parent / "MacOS") / "po-leptos-desktop"
        for binary in (program, mcp):
            require(binary.is_file() and not binary.is_symlink() and os.access(binary, os.X_OK),
                    f"missing executable {binary}")
        report = {"frontend": files, "program": digest(program), "mcp_server": digest(mcp)}
        if built_here:
            # Never run a package passed to --verify. Only the binary this
            # invocation just produced can report its embedded inventory.
            actual = subprocess.check_output([program, "--list-bundled-assets"], timeout=60)
            require(json.loads(actual) == sorted(files), "unexpected assets embedded by Tauri")
        else:
            require(expected == report, "the native executables differ from the build")
        for path in tree.rglob("*"):
            if path.suffix in {".js", ".html", ".wasm"}:
                require(dist in path.parents, f"extra frontend outside dist: {path}")
    print(f"Verified {len(files)} packaged resources in {package}")
    return report


def build(out, *, macos_probe=False):
    require(sys.platform in {"darwin", "linux"}, "only Linux deb and macOS app are qualified here")
    kind = "app" if sys.platform == "darwin" else "deb"
    require(not macos_probe or kind == "app", "the WKWebView probe requires macOS")
    require(not out.exists(), "choose a new output directory")
    with tempfile.TemporaryDirectory(prefix="po-leptos-desktop-") as work:
        root = Path(work).resolve()
        # Copy sources from the working tree, including local edits to tracked
        # files. Packaging never edits the normal desktop manifest or dist/.
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO)
        for name in tracked.decode().split("\0"):
            if not name or name.startswith(("desktop/", "dist/", "frontend/", "front/dist/")):
                continue
            original = REPO / name
            if original.is_file():
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, dest)
                shutil.copymode(original, dest)
        env = os.environ.copy()
        env.pop("TAURI_CONFIG", None)
        env["CARGO_TARGET_DIR"] = str(root / "target")
        prepare_host(root / "desktop", kind, macos_probe=macos_probe)
        subprocess.run(["trunk", "build", "--release", "--locked", "--dist", str(root / "web")],
                       cwd=root / "front", env={**env, "CARGO_TARGET_DIR": str(root / "web-target")}, check=True)
        files = prepare(root / "web", root / "desktop", kind)
        features = "custom-protocol,project-orchestrator/obrain-backend"
        extra_bins = []
        if macos_probe:
            shutil.rmtree(root / "web-target")
            features += ",qualification-probe"
            extra_bins = ["--bin", "orchestrator"]
        subprocess.run(["cargo", "build", "--locked", "--release", "--no-default-features",
                        "--features", "obrain-backend", "--bin", "mcp_server", *extra_bins],
                       cwd=root, env=env, check=True)
        subprocess.run(["cargo", "tauri", "build", "--ci", "--no-sign", "--bundles", kind, "--",
                        "--locked", "--no-default-features", "--features", features],
                       cwd=root / "desktop/src-tauri", env=env, check=True)
        packages = list((root / "target/release/bundle").glob("*/*." + kind))
        require(len(packages) == 1, "expected one package")
        report = verify(packages[0], {"frontend": files}, built_here=True)
        out.mkdir(parents=True)
        if macos_probe:
            # Sibling migration CLI for this run only, never a resource in the app.
            shutil.copy2(root / "target/release/orchestrator", out / "orchestrator")
        package = out / packages[0].name
        if kind == "app":
            shutil.copytree(packages[0], package, symlinks=True)
        else:
            shutil.copyfile(packages[0], package)
        write_json(out / "resources.json", report)
        verify(package, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new output directory, or existing package with --verify")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="compare a package with its sibling resources.json")
    mode.add_argument("--macos-probe", action="store_true", help="build the disposable WKWebView test and CLI")
    args = parser.parse_args()
    if args.verify:
        verify(args.out, json.loads((args.out.parent / "resources.json").read_text()))
    else:
        build(args.out.resolve(), macos_probe=args.macos_probe)
