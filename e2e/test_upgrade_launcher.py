"""The sharing fixture adds exactly one expected control, even on restart."""
import unittest

from launch import check_membership, check_no_checkout, primary_project


def members(*ids):
    return [{"id": i} for i in ids]


class NotesProject(unittest.TestCase):
    def test_only_the_notes_fixture_omits_the_source(self):
        default = primary_project("/tmp/checkout", False)
        notes = primary_project("/tmp/checkout", True)
        self.assertEqual(default, {**notes, "root_path": "/tmp/checkout"})
        self.assertEqual(notes, {"name": "Ws Proof", "slug": "ws-proof"})

    def test_confirm_the_same_project_and_an_empty_watcher_after_reopen(self):
        record = dict(id="main", slug="ws-proof", profile="software", root_path=None)
        watch = dict(watched_paths=[], watched_projects=[])
        check_no_checkout(record, watch, "main")
        for changed in [dict(id="other"), dict(slug="other"), dict(profile="work"), dict(root_path="/other")]:
            with self.subTest(changed=changed), self.assertRaises(RuntimeError):
                check_no_checkout({**record, **changed}, watch, "main")
        for key in watch:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                check_no_checkout(record, {**watch, key: ["unexpected"]}, "main")


class ProjectMembership(unittest.TestCase):
    def test_normal_workspace_still_requires_exactly_the_primary(self):
        check_membership(members("main"), "main", None)
        for actual in [(), ("other",), ("main", "control"), ("main", "main")]:
            with self.subTest(actual=actual), self.assertRaises(RuntimeError):
                check_membership(members(*actual), "main", None)

    def test_sharing_keeps_both_identities_in_any_order(self):
        for actual in [("control", "main"), ("main", "control")]:
            check_membership(members(*actual), "main", "control")
        for actual in [(), ("main",), ("control",), ("main", "other"),
                       ("main", "control", "other"), ("main", "main")]:
            with self.subTest(actual=actual), self.assertRaises(RuntimeError):
                check_membership(members(*actual), "main", "control")
        with self.assertRaises(RuntimeError):
            check_membership(members("main", "main"), "main", "main")
