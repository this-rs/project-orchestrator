"""Synthetic packages and a loopback fixture. The launcher test uses an argument recorder."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from threading import Thread
import unittest

from check_standalone import LAUNCHER, LICENSES, PROGRAMS, REPO, archive, candidate, served
from desktop.leptos.build import check_dist, prepare

JS = "po-front-1234567890abcdef.js"
WASM = "po-front-1234567890abcdef_bg.wasm"
CHAT = "chat-72eca895c0b9995c.css"
HTML = f'''<html><head><link href="/next/po-01234567.css" rel="stylesheet">
<link rel="stylesheet" href="/next/{CHAT}"></head>
<body><script type="module">import init from "/next/{JS}";
await init("/next/{WASM}");</script></body></html>'''.encode()


class Distribution(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "candidate"
        self.bundle = Path(temp.name) / "candidate.tar.gz"
        web = self.root / "dist/next"
        web.mkdir(parents=True)
        for name in PROGRAMS:
            (self.root / name).write_bytes(b"fixture")
            (self.root / name).chmod(0o755)
        shutil.copyfile(LAUNCHER, self.root / LAUNCHER.name)
        for name in LICENSES:
            shutil.copyfile(REPO / name, self.root / name)
        for name in ("logo-192.png", "favicon.ico"):
            shutil.copyfile(REPO / "front/assets" / name, web / name)
        shutil.copytree(REPO / "front/assets/fonts", web / "fonts")
        shutil.copytree(REPO / "front/texts", web / "texts")
        (web / "index.html").write_bytes(HTML)
        (web / WASM).write_bytes(b"\x00asm\x01\0\0\0")
        (web / JS).write_bytes(b"const __wbindgen = WebAssembly;")
        (web / "po-01234567.css").write_text("body {}")
        (web / CHAT).write_text(".po-chat {}")
        self.web = web
        self.files = candidate(self.root)

    def test_linked_stylesheets_in_both_packages(self):
        self.check_sheets(self.web, (self.web / "index.html",), lambda: candidate(self.root))
        desktop = self.root.parent / "desktop"
        (desktop / "src-tauri").mkdir(parents=True)
        prepare(self.web, desktop, "deb")
        dist = desktop / "dist"
        self.check_sheets(dist / "next", (dist / "index.html", dist / "next/index.html"),
                          lambda: check_dist(dist))

    def check_sheets(self, web, entries, validate):
        validate()
        original = entries[0].read_bytes()
        for name in ("po-01234567.css", CHAT):
            sheet = web / name
            content = sheet.read_bytes()
            sheet.unlink()
            with self.assertRaises(ValueError):
                validate()
            sheet.write_bytes(content)
        for name in ("chat-deadbeef.css", "po.css", "chat-extra.css", "old.css"):
            extra = web / name
            extra.write_text("body {}")
            with self.assertRaises(ValueError):
                validate()
            extra.unlink()
        for changed in (
            original.replace(CHAT.encode(), b"po-01234567.css"),
            original.replace(b"po-01234567.css", b"tmp").replace(CHAT.encode(), b"po-01234567.css")
                    .replace(b"tmp", CHAT.encode()),
            original.replace(CHAT.encode(), b"chat-abcdef.css"),
            original.replace(b'rel="stylesheet"', b'rel="preload"', 1),
            original.replace(b"</head>", b'<link rel="stylesheet" href="/next/' + CHAT.encode() + b'"></head>'),
        ):
            for entry in entries:
                entry.write_bytes(changed)
            with self.assertRaises(ValueError):
                validate()
        for entry in entries:
            entry.write_bytes(original)
        validate()

    def test_round_trip_and_no_overwrite(self):
        archive(self.root, self.bundle, self.files, pack=True)
        archive(self.root, self.bundle, self.files)
        with self.assertRaises(FileExistsError):
            archive(self.root, self.bundle, self.files, pack=True)

    def test_require_the_original_executable_launcher(self):
        wrapper = self.root / LAUNCHER.name
        wrapper.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "execution bit"):
            candidate(self.root)
        wrapper.chmod(0o755)
        wrapper.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "unexpected standalone launcher"):
            candidate(self.root)

    def test_launch_from_previous_install_and_refuse_overlays(self):
        old = self.root.parent / "old installation"
        (old / "dist/next").mkdir(parents=True)
        (old / "dist/index.html").write_text("legacy")
        (old / "dist/next/index.html").write_text("older Leptos")
        (old / "config.yaml").write_text("server:\n  frontend_path: ./dist\n")
        new = self.root.rename(self.root.parent / "new package")
        (new / "orchestrator").write_text('#!/bin/sh\nprintf "%s\\n" "$PWD" "$@"\n')
        (old / "serve").symlink_to(new / LAUNCHER.name)

        def run(*options):
            return subprocess.run([old / "serve", *options], cwd=old, text=True, capture_output=True,
                                  env={"PATH": os.environ["PATH"], "FRONTEND_PATH": str(old / "dist")})

        options = ["--config", "./config.yaml", "--port", "8892", "--read-only"]
        result = run(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            str(old.resolve()), "serve", "--leptos-only", "--frontend-path", str(new.resolve() / "dist"), *options])
        for arg in ("--frontend-path=./dist", "--no-frontend", "--leptos-only"):
            self.assertEqual(run(arg).returncode, 2)
        stale = new / "dist/index.html"
        stale.write_text("legacy shell")
        self.assertEqual(run().returncode, 1)
        self.assertEqual(stale.read_text(), "legacy shell")
        stale.unlink()
        (new / "dist/assets").mkdir()
        self.assertEqual(run().returncode, 1)
        (new / "dist/assets").rmdir()
        (new / "dist/next").rename(new / "previous")
        self.assertEqual(run().returncode, 1)
        (new / "dist/next").symlink_to(old / "dist/next")
        self.assertEqual(run().returncode, 1)
        self.assertEqual((old / "dist/index.html").read_text(), "legacy")
        self.assertEqual((old / "config.yaml").read_text(), "server:\n  frontend_path: ./dist\n")

    def test_reject_old_layout_even_with_a_valid_next_index(self):
        for name in ("index.html", "dist/index.html", "dist/assets/index-old.js",
                     "dist/next/index-legacy.js", "dist/next/native.js", "dist/next/po-front.js"):
            with self.subTest(name=name):
                path = self.root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"old")
                with self.assertRaises(ValueError):
                    candidate(self.root)
                path.unlink()
                if path.parent.name == "assets":
                    path.parent.rmdir()
        (self.web / "old").symlink_to(self.web / "index.html")
        with self.assertRaises(ValueError):
            candidate(self.root)

    def test_reject_wrong_bootstrap(self):
        for name, payload in (
            ("index.html", HTML + b'<script src="/assets/app.js"></script>'),
            ("index.html", HTML + b'<meta http-equiv="refresh" content="0;url=/index.html">'),
            ("index.html", HTML.replace(b"/next/", b"https://example.invalid/next/")),
            ("index.html", HTML.replace(b"type=\"module\"", b"type=\"text/javascript\"")),
            (JS, b"__wbindgen = WebAssembly; location.href='../index%2ehtml'"),
            (JS, b"__wbindgen = WebAssembly; import 'react-dom'"),
            ("po-01234567.css", b"body {background:url('/assets/logo.svg')}"),
            (CHAT, b".po-chat {background:url('/assets/logo.svg')}"),
            (WASM, b"not wasm"),
        ):
            with self.subTest(name=name, payload=payload):
                path = self.web / name
                previous = path.read_bytes()
                path.write_bytes(payload)
                with self.assertRaises(ValueError):
                    candidate(self.root)
                path.write_bytes(previous)

    def test_archive_must_equal_the_build(self):
        index = "dist/next/index.html"
        for variant in ("extra", "duplicate", "changed", "missing", "link", "mode"):
            with self.subTest(variant=variant):
                with tarfile.open(self.bundle, "w:gz") as bundle:
                    for name in self.files:
                        if name != index or variant not in {"missing", "link", "changed"}:
                            meta = bundle.gettarinfo(str(self.root / name), arcname=name)
                            if variant == "mode" and name == "orchestrator":
                                meta.mode = 0o644
                            with (self.root / name).open("rb") as stream:
                                bundle.addfile(meta, stream)
                    if variant in {"extra", "duplicate", "changed", "link"}:
                        entry = tarfile.TarInfo("dist/assets/index.js" if variant == "extra" else index)
                        if variant == "link":
                            entry.type, entry.linkname = tarfile.SYMTYPE, "../../index.html"
                        else:
                            entry.size = len(HTML)
                        bundle.addfile(entry, io.BytesIO(b"x" * len(HTML)))
                with self.assertRaises(ValueError):
                    archive(self.root, self.bundle, self.files)

    def test_served_bytes_and_routes(self):
        resources = {"/" + name[5:]: (self.root / name).read_bytes()
                     for name in self.files if name.startswith("dist/")}
        redirects = ("/", "/index.html", "/next/index.html", "/workspace-selector")
        resources.update({"/next/": HTML, "/next/workspace/convergence/notes": HTML,
                          "/next/po-mode.json": b'{"leptos_only":true}'})

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                code = 307 if self.path in redirects else 200 if self.path in resources else 404
                self.send_response(code)
                if code == 307:
                    self.send_header("Location", "/next/")
                self.end_headers()
                if code == 200:
                    self.wfile.write(resources[self.path])

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                served(url, self.files)
                for path in ("/next/", "/next/" + JS, "/assets/index-old.js", "/next/po-mode.json"):
                    with self.subTest(path=path):
                        old = resources.get(path)
                        resources[path] = b'{"leptos_only":false}'
                        with self.assertRaises(ValueError):
                            served(url, self.files)
                        if old is None:
                            del resources[path]
                        else:
                            resources[path] = old
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
