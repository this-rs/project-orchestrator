"""Synthetic verifier checks. No browser or storage claims are made here."""
from copy import deepcopy
import unittest
from uuid import uuid4

from verify_skills import oracle, PHASES, SLUGS, verify

REACT = "a" * 40
PO = "b" * 40


def fixture(with_import):
    runs = []
    for mode in ("term", "kill"):
        projects = [dict(id=str(uuid4()), slug=s, name="Form " + s) for s in SLUGS]
        ids = [dict(id=str(uuid4()), note=str(uuid4())) if with_import else dict(id=str(uuid4()))
               for _ in range(4 if with_import else 2)]
        packages = [uuid4().hex + uuid4().hex for _ in range(2)] if with_import else []
        phases = [deepcopy(dict(oracle(p, projects, ids, packages, with_import),
                                chromium="140.0.0.0")) for p in PHASES]
        servers = [dict(pid=10 + i, create=(i == 0),
                        exit=-9 if mode == "kill" and i < 2 else -15) for i in range(3)]
        runs.append(dict(mode=mode, phases=phases, servers=servers))
    return dict(backend="obrain", po_sha=PO, react_sha=REACT, skipped=[], runs=runs)


class VerifySkills(unittest.TestCase):
    def setUp(self):
        self.data = fixture(True)
        self.start, self.middle, self.after = self.data["runs"][1]["phases"]

    def rejected(self):
        with self.assertRaises(ValueError):
            verify(self.data, True, REACT, PO)

    def test_complete_and_scoped(self):
        for imports, expected in ((True, [80, 81, 82]), (False, [80, 81])):
            data = fixture(imports)
            self.assertEqual(verify(data, imports, REACT, PO)["browser_operations"], expected)
            with self.assertRaises(ValueError):
                verify(data, not imports, REACT, PO)

    def test_missing_items(self):
        for phase in (self.start, self.middle, self.after):
            for key in ("dom", "reads", "writes", "fixtures", "invalid"):
                items = phase[key]
                for i in range(len(items)):
                    with self.subTest(phase=phase["phase"], key=key, i=i):
                        item = items.pop(i)
                        self.rejected()
                        items.insert(i, item)

    def test_recreated_base(self):
        self.data["runs"][0]["servers"][2]["create"] = True
        self.rejected()

    def test_kill_missing(self):
        self.data["runs"][1]["servers"][0]["exit"] = -15
        self.rejected()

    def test_wrong_version(self):
        self.data["react_sha"] = PO
        self.rejected()

    def test_owner_lost(self):
        self.middle["writes"][0]["body"]["project_id"] = None
        self.rejected()

    def test_different_name(self):
        self.start["writes"][1]["body"]["name"] = "Discard"
        self.rejected()

    def test_wrong_editor(self):
        self.middle["writes"][0]["client"] = "react"
        self.rejected()

    def test_missing_project_after_restart(self):
        self.after["reads"][0]["lists"][1] = []
        self.rejected()

    def test_member_changed(self):
        self.after["reads"][0]["members"][2][0]["content"] = "different"
        self.rejected()

    def test_wrong_signed_package(self):
        self.middle["writes"][2]["body"]["package"] = self.middle["fixtures"][1]["package"]
        self.rejected()

    def test_import_digest_reuse(self):
        self.middle["fixtures"][1]["package"] = self.middle["fixtures"][0]["package"]
        self.rejected()

    def test_unsigned(self):
        self.middle["fixtures"][0]["signed"] = False
        self.rejected()

    def test_source_leak(self):
        self.after["reads"][0]["details"][2]["project_id"] = self.middle["projects"][0]["id"]
        self.rejected()

    def test_duplicate_identity(self):
        self.middle["ids"][2]["note"] = self.middle["ids"][0]["note"]
        self.rejected()

    def test_dom_stale(self):
        self.after["dom"][0]["rows"][1]["status"] = "Emerging"
        self.rejected()

    def test_repeat(self):
        self.after["writes"] = self.middle["writes"]
        self.rejected()


if __name__ == "__main__":
    unittest.main()
