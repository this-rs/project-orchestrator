"""Portable checks of the macOS qualification harness. No GUI or service needed."""
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import plistlib
import subprocess
import tempfile
import tomllib
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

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
        # No process starts in this test. Only the integrated run needs an available port.
        with patch.object(mac, "port", return_value=61002), patch.dict(mac.po.COMPTE):
            old = mac.legacy_profile(self.root, pair)
        original = old.read_bytes()
        self.assertEqual(json.loads(original)["server"], {"port": 61002, "bind_addr": mac.LOCAL})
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

    def test_profile_keeps_unknown_fields_and_disabled_migration(self):
        old = {
            "storage": {"backend": "default", "future": {"limits": [3, 5]},
                        "migration": {"from": None, "rollback": False, "disposable": False}},
            "desktop": {"http_enabled": True, "http_bind_addr": "127.0.0.1", "future": 1},
            "chat": {"auto_update_cli": False, "process_path": "/test-config/custom"},
            "auth": {"root_account": {"email": "fixture@example.invalid"}},
            "unrecognized": {"nested": ["retained"]},
        }
        original = json.dumps(old).encode()
        path = mac.candidate_profile(self.root, original)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        saved = json.loads(path.read_bytes())
        self.assertEqual(saved["storage"]["future"], old["storage"]["future"])
        self.assertEqual(saved["storage"]["migration"], old["storage"]["migration"])
        self.assertEqual(saved["unrecognized"], old["unrecognized"])
        self.assertEqual(saved["desktop"]["future"], 1)
        self.assertEqual(saved["auth"], old["auth"])
        for section, key, wrong in [("storage", "future", {}), ("storage", "obrain_create", True),
                                    ("desktop", "http_enabled", True), ("desktop", "future", True),
                                    ("chat", "process_path", ""), ("auth", "root_account", {})]:
            changed = json.loads(path.read_bytes())
            changed[section][key] = wrong
            with self.subTest(section=section, key=key), self.assertRaises(AssertionError):
                mac.check_profile(self.root, original, json.dumps(changed))

    def test_rejects_migration_state_before_writing_a_copy(self):
        for migration in [{"from": "default"}, {"rollback": True}, {"disposable": True},
                          {"rollback": "false"}, None]:
            old = {"storage": {"backend": "default", "migration": migration}}
            with self.assertRaises(AssertionError):
                mac.candidate_profile(self.root, json.dumps(old))
            self.assertFalse((self.root / "config.yaml").exists())
        with self.assertRaises(AssertionError):
            mac.candidate_profile(self.root, '{"storage":{"backend":"obrain"}}')

    def test_password_account_id_must_match_at_each_read_and_stay_private(self):
        fixture = {"email": mac.po.COMPTE["email"], "is_root": True, "id": str(uuid4())}
        read = Mock(return_value=fixture)
        output = StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            old = mac.account_id(read)
            read.assert_called_once_with("/auth/me")
            self.assertEqual(mac.account_id(read, old), old)
            for mismatch in [dict(id=str(uuid4())), dict(id="invalid"), dict(id=None),
                             dict(email="different@example.invalid"), dict(is_root=False)]:
                with self.assertRaises(AssertionError) as error:
                    mac.account_id(Mock(return_value=fixture | mismatch), old)
                self.assertNotIn(fixture["email"], str(error.exception))
                self.assertNotIn(fixture["id"], str(error.exception))
            with self.assertRaisesRegex(AssertionError, "^desktop account unavailable or malformed$"):
                mac.account_id(Mock(side_effect=RuntimeError(str(fixture))), old)
        self.assertEqual(output.getvalue(), "")

    def test_integrated_run_refuses_existing_or_non_hosted_profile(self):
        with tempfile.TemporaryDirectory(prefix="po-mac-", dir="/tmp") as work:
            root = Path(work).resolve()
            with patch.object(mac.sys, "platform", "darwin"), patch.dict(os.environ, {
                    "GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "self-hosted"}):
                with self.assertRaises(AssertionError):
                    mac.require_isolated(root)
                os.environ["RUNNER_ENVIRONMENT"] = "github-hosted"
                mac.require_isolated(root)
                (root / "home").mkdir()
                with self.assertRaises(AssertionError):
                    mac.require_isolated(root)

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
                         [{"id": "b", "title": "second", "preview": ""},
                          {"id": "a", "title": "first", "preview": "rest"}])
        for bad in [("a",), ("b", "b"), ("a", "b", "a"), ("a", "new")]:
            with self.assertRaises(AssertionError):
                mac.reference(page(*bad), state)

    def test_probe_matches_visible_anchor_labels_in_the_document_language(self):
        labels = mac.anchor_labels()
        self.assertEqual(labels["en"], {"project": "Project", "plan": "Plan", "task": "Task"})
        self.assertEqual(labels["fr"]["project"], "Projet")
        probe = Path(__file__).with_name("macos_probe.js")
        # Run the actual predicate with only the DOM surface of one anchor.
        # Evaluating the script must still return the function called by Tauri.
        subprocess.run(["node", "-e", """
            const assert = require('node:assert/strict')
            const fs = require('node:fs')
            const labels = JSON.parse(fs.readFileSync(0, 'utf8'))
            const html = {lang: 'en'}
            const context = {document: {documentElement: html}}
            const probe = require('node:vm').runInNewContext(fs.readFileSync(process.argv[1], 'utf8'), context)
            assert.equal(typeof probe, 'function')
            const fact = {getClientRects: () => [1]}
            let facts = [fact]
            const row = {querySelectorAll(selector) {
              assert.equal(selector, '.po-row-facts > .po-fact')
              return facts
            }}
            const words = {closest(selector) { assert.equal(selector, 'li.po-row'); return row }}
            const accepts = (lang, kind, value) => {
              html.lang = lang
              fact.innerText = value
              return context.showsAnchorKind(words, labels, kind)
            }
            for (const [code, kinds] of Object.entries(labels)) {
              const lang = ({pt: 'pt-BR', zh: 'zh-Hans'})[code] || code
              for (const [kind, label] of Object.entries(kinds)) assert(accepts(lang, kind, label))
            }
            assert(!accepts('en', 'project', 'project'))
            assert(!accepts('fr', 'project', 'Project'))
            assert(!accepts('en', 'task', 'Plan'))
            assert(!accepts('xx', 'project', 'Project'))
            facts = []
            assert(!accepts('en', 'project', 'Project'))
            facts = [fact, fact]
            assert(!accepts('en', 'project', 'Project'))
            facts = [fact]
            fact.getClientRects = () => []
            assert(!accepts('en', 'project', 'Project'))
        """, probe], input=json.dumps(labels), text=True, check=True, timeout=15)

    def test_native_samples_need_the_same_complete_links_on_both_stores(self):
        targets = {"project": "p", "plan": "a", "task": "b"}
        anchors = [dict(entity_type=k, entity_id=v) for k, v in targets.items()]
        state = dict(targets, decision="d", notes={"old": {}, "new": {}},
                     search={"orchiddepot": "old", "orchidretour": "new"},
                     anchors={"old": anchors, "new": anchors[::-1]})
        self.assertEqual(mac.linked_notes(state), dict(targets, decision="d", notes=["old", "new"]))
        for wrong in [anchors[:-1], anchors + anchors[:1], anchors[:-1] + anchors[:1],
                      anchors[:-1] + [dict(entity_type="task", entity_id="other")]]:
            with self.subTest(wrong=wrong), self.assertRaises(AssertionError):
                mac.linked_notes(dict(state, anchors={"old": anchors, "new": wrong}))
        with self.assertRaises(AssertionError):
            mac.linked_notes(dict(state, search={"orchiddepot": "old", "orchidretour": "old"}))


if __name__ == "__main__":
    unittest.main()
