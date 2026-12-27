"""Portable checks of the macOS qualification harness. No GUI or service needed."""
from io import BytesIO
import json
import os
from pathlib import Path
import plistlib
import tempfile
import tomllib
import unittest
from unittest.mock import Mock, patch

import build
import macos_upgrade as mac


class Desktop(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()

    def test_isolated_environment(self):
        with patch.dict(os.environ, {"HOME": "/user", "GH_TOKEN": "private", "STORAGE_BACKEND": "old"}):
            env = mac.environment(self.root)
        self.assertEqual(env["HOME"], str(self.root / "home"))
        self.assertEqual(env["CFFIXED_USER_HOME"], env["HOME"])
        self.assertNotIn("GH_TOKEN", env)
        self.assertNotIn("STORAGE_BACKEND", env)

    @patch.object(mac, "record")
    def test_desktop_checks_both_services_before_accepting_http_200(self, record):
        child = Mock()
        child.poll.return_value = None
        replies = [BytesIO(json.dumps({"services": {
            "neo4j": "connected", "meilisearch": status}}).encode())
            for status in ("disconnected", "connected")]
        with patch.object(mac, "urlopen", side_effect=replies) as get, patch.object(mac.time, "sleep"):
            mac.ready(child, "http://127.0.0.1:61002", "desktop", desktop=True)
        self.assertEqual(get.call_count, 2)
        record.assert_called_once_with("historical-services", neo4j="connected", meilisearch="connected")

    def test_migration_uses_a_copy_and_refuses_overwrite(self):
        pair = {"NEO4J_URI": "bolt://127.0.0.1:61000", "MEILISEARCH_URL": "http://127.0.0.1:61001",
                "MEILISEARCH_KEY": "ephemeral-secret"}
        old = mac.legacy_profile(self.root, pair)
        original = old.read_bytes()
        self.assertEqual(json.loads(original)["neo4j"]["uri"], pair["NEO4J_URI"])
        self.assertEqual(json.loads(original)["meilisearch"]["url"], pair["MEILISEARCH_URL"])
        self.assertNotIn(pair["MEILISEARCH_KEY"].encode(), original)
        new = mac.candidate_profile(self.root, original)
        self.assertNotEqual(old, new)
        self.assertEqual(old.read_bytes(), original)
        expected = json.loads(original)
        self.assertTrue(expected["desktop"]["http_enabled"])
        expected["desktop"]["http_enabled"] = False
        expected["storage"] = {"backend": "obrain", "obrain_path": str(self.root / "obrain"),
                               "obrain_create": False}
        self.assertEqual(json.loads(new.read_bytes()), expected)
        with self.assertRaises(FileExistsError):
            mac.candidate_profile(self.root, original)

    def test_release_identity_and_executable(self):
        app = self.root / mac.NAME
        program = app / "Contents/MacOS/po"
        program.parent.mkdir(parents=True)
        program.touch(mode=0o755)
        info = {"CFBundleIdentifier": mac.ID, "CFBundleShortVersionString": "0.0.21", "CFBundleExecutable": "po"}
        plist = app / "Contents/Info.plist"
        plist.write_bytes(plistlib.dumps(info))
        self.assertEqual(mac.executable(app, True), program)
        with self.assertRaises(AssertionError):
            mac.executable(app, False)
        for key, bad in [("CFBundleShortVersionString", "0.0.20"), ("CFBundleExecutable", str(program))]:
            plist.write_bytes(plistlib.dumps(dict(info, **{key: bad})))
            with self.assertRaises(AssertionError):
                mac.executable(app, True)

    def test_probe_is_opt_in_and_does_not_grant_ipc(self):
        for target, probe in [("deb", False), ("app", False), ("app", True)]:
            desktop = self.root / f"{target}-{probe}"
            build.prepare_host(desktop, target, macos_probe=probe)
            host = desktop / "src-tauri"
            features = tomllib.loads((host / "Cargo.toml").read_text())["features"]
            self.assertNotIn("qualification-probe", features.get("default", []))
            self.assertEqual(features["qualification-probe"], [])
            for suffix in ("rs", "js"):
                self.assertEqual((host / f"src/macos_probe.{suffix}").is_file(), probe)
            acl = json.loads((host / "capabilities/leptos.json").read_text())
            self.assertEqual(acl["permissions"], ["allow-" + k.replace("_", "-") for k in build.COMMANDS])

    def test_reference_requires_all_notes_once_and_preserves_order(self):
        state = {"notes": {"a": {"content": "first\nrest"}, "b": {"content": "second"}}}

        def page(*ids):
            return lambda _: {"items": [{"id": uid} for uid in ids]}

        self.assertEqual(mac.reference(page("b", "a"), state),
                         [{"id": "b", "title": "second"}, {"id": "a", "title": "first"}])
        for bad in [("a",), ("b", "b"), ("a", "b", "a"), ("a", "new")]:
            with self.assertRaises(AssertionError):
                mac.reference(page(*bad), state)


if __name__ == "__main__":
    unittest.main()
