"""Regression tests for the disposable React/Leptos mount and entry points."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from form_runner import check_clients, mount_clients


class MixedClientTests(TestCase):
    def setUp(self):
        scope = TemporaryDirectory()
        self.addCleanup(scope.cleanup)
        work = Path(scope.name)
        self.react = work / "witness/dist"
        self.next = work / "candidate/dist/next"
        self.dist = work / "fixture/dist"
        self.dist.parent.mkdir()
        self.react.mkdir(parents=True)
        self.next.mkdir(parents=True)
        (self.react / "index.html").write_bytes(b"react")
        (self.next / "index.html").write_bytes(b"leptos")
        (self.react / "next").mkdir()
        (self.react / "next/index.html").write_bytes(b"stale")

    def test_only_the_fixture_contains_both_clients(self):
        mount_clients(self.dist, self.react, self.next)
        self.assertEqual((self.dist / "index.html").read_bytes(), b"react")
        self.assertEqual((self.dist / "next/index.html").read_bytes(), b"leptos")
        self.assertEqual((self.react / "next/index.html").read_bytes(), b"stale")
        self.assertEqual(list(self.next.parent.iterdir()), [self.next])

    def test_identical_clients_cannot_prove_coexistence(self):
        with self.assertRaises(ValueError):
            mount_clients(self.dist, self.react, self.react)
        self.assertFalse(self.dist.exists())

    def test_rejects_redirects_and_substitution(self):
        mount_clients(self.dist, self.react, self.next)
        base = "http://127.0.0.1:1234"
        responses = {
            "/next/po-mode.json": b'{"leptos_only":false}',
            "/workspace/forms-proof/plans": b"react",
            "/next/workspace/forms-proof/plans": b"leptos",
            "/workspace/forms-proof/skills": b"react",
            "/next/workspace/forms-proof/skills/manage": b"leptos",
        }
        redirected = None

        def serve(url, timeout):
            route = url.removeprefix(base)
            reply = BytesIO(responses[route])
            reply.geturl = lambda: base + "/next/" if redirected == route else url
            return reply

        with patch("form_runner.urlopen", side_effect=serve) as request:
            check_clients(base, self.dist)
            self.assertEqual(request.call_count, len(responses))
            redirected = "/workspace/forms-proof/skills"
            with self.assertRaises(RuntimeError):
                check_clients(base, self.dist)
            redirected = None
            responses["/next/workspace/forms-proof/skills/manage"] = b"react"
            with self.assertRaises(RuntimeError):
                check_clients(base, self.dist)
            responses["/next/po-mode.json"] = b'{"leptos_only":true}'
            with self.assertRaisesRegex(RuntimeError, "both clients"):
                check_clients(base, self.dist)
