"""The sharing fixture adds exactly one expected control, even on restart."""
import unittest

from launch import check_membership


def members(*ids):
    return [{"id": i} for i in ids]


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
